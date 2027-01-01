"""Real cached KAI generations, including the Gradio streaming event."""
import asyncio
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
import torch
from training import chat, cli, qwen
from kai_model import ple_config


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    from tests.resume_helpers import prepare_fixture
    root = tmp_path_factory.mktemp('chat-full-kai')
    prepare_fixture(root, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
    output = root / 'run'
    with patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 256}):
        cli.main(['train', 'cpt', '--model', str(root/'tiny'), '--data', str(root/'cpt'),
                  '--output', str(output), '--device', 'cpu', '--kai', '--lastkv-chunk-size', '16',
                  '--max-length', '32', '--optimizer', 'mix', '--max-steps', '1',
                  '--gradient-accumulation', '1', '--no-wandb', '--no-hf-upload', '--no-data-cache',
                  '--eval-every', '0', '--validation-windows', '1'])
        loaded = chat.load_chat(output, 'cpu')
    assert loaded.model.model.kai_lastkv_chunk_size == 16
    return loaded


def first_turn(session, session_id, text='A long context ' * 24):
    text = text.strip()
    result = session.generate(text, [], 8, 0, session_id=session_id)
    assert result.first_token_seconds is not None and result.first_token_seconds > 0
    assert result.elapsed_seconds >= result.first_token_seconds
    assert result.generated_tokens == len(result.token_ids) and result.generated_tokens > 0
    assert session._prefix_cache is not None
    return result, [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': result.text}]


def test_actual_full_kai_prefix_cache_matches_cold_tokens_and_avoids_reprefill(session):
    session._prefix_cache = None
    first, history = first_turn(session, 'a')
    entry = session._prefix_cache
    assert entry.session_id == 'a'
    # Fixture mimics official Qwen serialization: generation starts with an
    # empty thinking stub, a past assistant in history omits that stub.
    prompt0 = qwen.render_prompt(session.tokenizer, history[:1])
    stable0 = session.tokenizer.apply_chat_template(history[:1], tokenize=False,
                                                     add_generation_prompt=False, enable_thinking=False)
    assert prompt0 != stable0 and prompt0.startswith(stable0)
    assert entry.ids == tuple(session.tokenizer(stable0, add_special_tokens=False)['input_ids'])
    warm = session.generate('Follow up', history, 8, 0, session_id='a')
    assert warm.reused_prefix_tokens == len(entry.ids) > 256
    assert warm.reused_prefix_tokens < warm.prompt_tokens
    cold = session.generate('Follow up', history, 8, 0)
    assert warm.token_ids == cold.token_ids
    assert warm.text == cold.text
    assert warm.generated_tokens == cold.generated_tokens
    assert warm.first_token_seconds is not None and cold.first_token_seconds is not None
    print(f'CPU real full KAI: reused {warm.reused_prefix_tokens}/{warm.prompt_tokens}, '
          f'TTFT cold={cold.first_token_seconds:.3f}s warm={warm.first_token_seconds:.3f}s, '
          f'decode cold={cold.decode_tokens_per_second} warm={warm.decode_tokens_per_second}')


def test_session_change_retry_edit_and_cancellation_cannot_reuse_unrelated_state(session):
    first, history = first_turn(session, 'first')
    other = session.generate('Follow up', history, 4, 0, session_id='second')
    assert other.reused_prefix_tokens == 0
    retry = session.generate('Follow up', history, 4, 0, session_id='second')
    assert retry.reused_prefix_tokens == 0 and retry.token_ids == other.token_ids
    edit = [{'role': 'user', 'content': 'Different'}] + history[1:]
    changed = session.generate('Follow up', edit, 4, 0, session_id='second')
    assert changed.reused_prefix_tokens == 0
    cancelled = Event()
    with pytest.raises(RuntimeError, match='cancelled'):
        cancelled.set()
        session.generate('Next', edit, 4, 0, session_id='second', cancel_event=cancelled)
    assert session._prefix_cache is None
    with patch.object(session, 'prefix_cache_enabled', False):
        disabled = session.generate('Disabled', [], 4, 0, session_id='second')
        assert disabled.reused_prefix_tokens == 0 and session._prefix_cache is None


def test_short_cold_prompt_does_not_add_an_extra_prefill(session):
    session._prefix_cache = None
    widths = []
    def count(module, args, kwargs):
        widths.append(kwargs['input_ids'].size(-1))
    handle = session.model.register_forward_pre_hook(count, with_kwargs=True)
    try:
        result = session.generate('Short', [], 1, 0, session_id='short')
    finally:
        handle.remove()
    assert result.generated_tokens == 1
    assert widths == [result.prompt_tokens]


def test_streaming_yields_actual_generation_and_cancel_drops_prefix(session):
    session._prefix_cache = None
    generator = session.stream_reply('Write a reply', [], 12, 0, session_id='stream')
    first = next(generator)
    assert isinstance(first, str)
    generator.close()
    assert session._prefix_cache is None
    import threading
    assert not any(t.name == 'kai-chat-generation' and t.is_alive() for t in threading.enumerate())
    final = list(session.stream_reply('Write a reply', [], 12, 0, session_id='stream'))
    cold = session.generate('Write a reply', [], 12, 0)
    assert final and final[-1] == cold.text


@pytest.mark.skipif(find_spec('gradio') is None, reason='optional pinned Gradio runtime not installed')
def test_real_gradio_stream_event_reuses_exact_session_prefix(session):
    import gradio as gr
    from gradio.helpers import special_args

    session._prefix_cache = None
    interface = chat.build_ui(session, max_new_tokens=8, temperature=0)
    assert interface.is_generator
    results = []
    actual_generate = session.generate
    def witness(*args, **kwargs):
        result = actual_generate(*args, **kwargs)
        results.append(result)
        return result
    async def turn(message, history, session_id):
        request = gr.Request(session_hash=session_id)
        args, _, _, _ = special_args(interface.fn, inputs=[message, history, 8, 0., .9], request=request)
        assert args[-1] is request
        replies = []
        async for item in interface._stream_fn(*args):
            replies.append(item)
        return replies
    async def run():
        text = ('Gradio conversation context ' * 12).strip()
        first = await turn(text, [], 'browser-1')
        assert first and first[-1][1][-1]['role'] == 'assistant'
        history = first[-1][1]
        prefix = session._prefix_cache
        assert prefix.session_id == 'browser-1'
        second = await turn('Continue', history, 'browser-1')
        assert second and second[-1][1][-1]['role'] == 'assistant'
        assert len(results) == 2 and results[1].reused_prefix_tokens == len(prefix.ids) > 256
        assert session._prefix_cache is not None
        cold = session.generate('Continue', history, 8, 0)
        assert second[-1][0] == cold.text
        request = gr.Request(session_hash='cancel-browser')
        args, _, _, _ = special_args(interface.fn, inputs=['Stop after the first token', [], 100, 0., .9],
                                     request=request)
        iterator = interface._stream_fn(*args)
        await anext(iterator)
        await iterator.aclose()
        assert session._prefix_cache is None
    with patch.object(session, 'generate', side_effect=witness):
        asyncio.run(run())
