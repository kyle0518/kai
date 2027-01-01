"""Interactive Gradio chat for a saved full-parameter KAI checkpoint.

The command module stays stdlib-only at import time. PyTorch, Transformers and
Gradio are loaded only after argument parsing so ``kai chat --help`` remains a
lightweight offline operation.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from copy import deepcopy
import math
from pathlib import Path
import threading
import time
from queue import SimpleQueue


@dataclass(frozen=True)
class ChatReply:
    """Generated text plus token-level stop information for tests and callers."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    stop: str
    first_token_seconds: float | None = None
    elapsed_seconds: float = 0.
    reused_prefix_tokens: int = 0
    token_ids: tuple[int, ...] = ()

    @property
    def decode_tokens_per_second(self):
        duration = self.elapsed_seconds - (self.first_token_seconds or 0.)
        return ((self.generated_tokens - 1) / duration
                if self.first_token_seconds is not None and self.generated_tokens > 1 and duration > 0 else None)


@dataclass(frozen=True)
class _PrefixCache:
    session_id: str
    ids: tuple[int, ...]
    cache: object
    saved_at: float


def _stable_prefix(tokenizer, messages, prompt_ids):
    """Find the canonical completed-message prefix, not the assistant think stub.

    Some Qwen templates remove an empty thinking block when the assistant
    response becomes history. Re-rendering that history invalidates a cache
    past the removed tokens. Save only the exact prefix which precedes the
    generation stub; no approximate match or rollback of LastKV/GDN.
    """
    rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=False, enable_thinking=False)
    ids = tokenizer(rendered, add_special_tokens=False, return_tensors='pt')['input_ids'][0].tolist()
    limit = min(len(ids), len(prompt_ids)-1)
    length = 0
    for candidate, actual in zip(ids[:limit], prompt_ids):
        if candidate != actual:
            break
        length += 1
    return length


def _copy_prefix_cache(cache):
    # Cached tensors and dictionaries are mutated by decode, while KAI checks
    # the identity of its owning backbone. Keep only that identity shared.
    owner = getattr(cache, 'owner', None)
    return deepcopy(cache, {id(owner): owner} if owner is not None else {})


class _TokenProgress:
    """A Transformers streamer that records actual token IDs, not elapsed text chunks."""
    def __init__(self, tokenizer, start, callback):
        self.tokenizer = tokenizer
        self.start = start
        self.callback = callback
        self.first_token_seconds = None
        self.initial = True
        self.ids = []
        self.last_update = 0.
        self.last_text = None

    def put(self, tokens):
        # generate() first sends the entire prompt, even when prefill is cached.
        if self.initial:
            self.initial = False
            return
        now = time.perf_counter()
        if self.first_token_seconds is None:
            self.first_token_seconds = now - self.start
        self.ids.extend(tokens.reshape(-1).tolist())
        if self.callback is not None and (self.last_update == 0. or now - self.last_update >= .04):
            self.last_update = now
            # A partial UTF-8 byte sequence can decode to a replacement char
            # until the next token arrives. Don't show that transient suffix.
            text = self.tokenizer.decode(self.ids, skip_special_tokens=True).strip().rstrip('\ufffd')
            if text != self.last_text:
                self.last_text = text
                self.callback(text)

    def end(self):
        pass


def _positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _port(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("expected an integer from 1 to 65535") from error
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("expected an integer from 1 to 65535")
    return number


def _token_limit(value):
    number = _positive_int(value)
    if number > 4096:
        raise argparse.ArgumentTypeError("expected an integer from 1 to 4096")
    return number


def _temperature(value):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("temperature must be a finite number in [0, 2]") from error
    if not math.isfinite(number) or not 0 <= number <= 2:
        raise argparse.ArgumentTypeError("temperature must be a finite number in [0, 2]")
    return number


def _top_p(value):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("top-p must be a finite number in [0.05, 1]") from error
    if not math.isfinite(number) or not 0.05 <= number <= 1:
        raise argparse.ArgumentTypeError("top-p must be a finite number in [0.05, 1]")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        prog="kai chat",
        description="Chat with a saved KAI checkpoint in a local Gradio web UI.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="checkpoint.pt, checkpoint.best.pt, or a run directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="inference device; auto uses CUDA when available (default: auto)")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
                        help="inference weight storage; auto uses native BF16 or FP16 on CUDA, FP32 on CPU")
    parser.add_argument("--attention-backend", choices=("sdpa", "eager"), default="sdpa",
                        help="inference attention backend (default: sdpa)")
    parser.add_argument("--parallelism", choices=("single", "dual", "auto"), default="single",
                        help="single GPU (default), explicit two-GPU sharding, or measured auto selection")
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=_port, default=7860,
                        help="interface port (default: 7860)")
    parser.add_argument("--share", action="store_true",
                        help="create a public Gradio share link (off by default)")
    parser.add_argument("--system-prompt",
                        help="optional system message prepended to every conversation")
    parser.add_argument("--max-new-tokens", type=_token_limit, default=256, metavar="N",
                        help="default UI generation limit, 1-4096 (default: 256)")
    parser.add_argument("--temperature", type=_temperature, default=0.7, metavar="T",
                        help="default UI sampling temperature in [0, 2]; 0 is greedy (default: 0.7)")
    parser.add_argument("--top-p", type=_top_p, default=0.9, metavar="P",
                        help="default UI nucleus sampling probability in [0.05, 1] (default: 0.9)")
    parser.add_argument("--no-prefix-cache", action="store_true",
                        help="disable exact-prefix reuse between turns in a single Gradio session")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed applied before each generation (default: 42)")
    return parser


def _message_text(content):
    """Accept plain text or Gradio's normalized list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if (not isinstance(block, dict) or block.get("type") != "text"
                    or not isinstance(block.get("text"), str)):
                raise ValueError("Chat history must contain only text content")
            texts.append(block["text"])
        return "".join(texts)
    raise ValueError("Chat history must contain role/content message dictionaries")


def _history_messages(history):
    """Normalize Gradio messages and legacy (user, assistant) pairs."""
    if not history:
        return []
    messages = []
    if all(isinstance(turn, dict) for turn in history):
        for turn in history:
            role = turn.get("role")
            if role not in ("system", "user", "assistant"):
                raise ValueError("Chat history must contain role/content message dictionaries")
            messages.append({"role": role, "content": _message_text(turn.get("content"))})
        return messages
    for turn in history:
        if not isinstance(turn, (list, tuple)) or len(turn) != 2:
            raise ValueError("Chat history must contain message dictionaries or user/assistant pairs")
        user, assistant = turn
        if user:
            messages.append({"role": "user", "content": str(user)})
        if assistant:
            messages.append({"role": "assistant", "content": str(assistant)})
    return messages


def generation_memory_bytes(model, prompt_tokens, total_tokens):
    """Estimate cache plus eager prefill score storage, excluding weights already loaded."""
    cfg = model.config
    decoder = model.model
    visits = getattr(decoder, 'schedule', tuple(range(len(cfg.layer_types))))
    full = sum(cfg.layer_types[i] == 'full_attention' for i in visits)
    delta = len(visits) - full
    element = decoder.embed_tokens.weight.element_size()
    chunk = getattr(decoder, 'kai_lastkv_chunk_size', None)
    if chunk and total_tokens >= chunk:
        positions = total_tokens + (full - 1) * (chunk + total_tokens % chunk)
    else:
        positions = total_tokens * full
    kv = positions * cfg.num_key_value_heads * cfg.head_dim * element * 2
    recurrent = delta * cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4
    tail = delta * (cfg.linear_conv_kernel_dim - 1) * (
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim) * element
    scores = 0
    if cfg._attn_implementation == 'eager':
        width = min(prompt_tokens, chunk) if chunk else prompt_tokens
        scores = cfg.num_attention_heads * width * prompt_tokens * 4
    return kv + recurrent + tail + scores


def _check_generation_memory(model, device, prompt_tokens, total_tokens):
    import torch

    if device.type != 'cuda':
        return
    need = generation_memory_bytes(model, prompt_tokens, total_tokens)
    free = torch.cuda.mem_get_info(device)[0]
    free += max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    if need >= free:
        raise ValueError(f'Estimated generation cache/workspace {need / 2**30:.2f} GiB exceeds the available '
                         f'{free / 2**30:.2f} GiB. Shorten history or the token limit, choose SDPA or lower --dtype.')


class CheckpointChat:
    """Serial generation boundary shared by the CLI, UI and CPU tests."""

    def __init__(self, model, tokenizer, *, device, system_prompt=None, seed=42,
                 checkpoint=None, step=None, model_id=None, trained_context=None, prefix_cache=True,
                 parallel_report=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.system_prompt = system_prompt
        self.seed = seed
        self.checkpoint = checkpoint
        self.step = step
        self.model_id = model_id
        self.trained_context = trained_context
        self._lock = threading.Lock()
        self.prefix_cache_enabled = prefix_cache
        self.parallel_report = parallel_report or {"requested": "single", "selected": "single"}
        # Retain at most ONE browser session's cache, with a reuse TTL.
        # Nothing is shared or looked up by prompt text alone. Generate mutates
        # a cache, so take it out of this slot before the first forward.
        self._prefix_cache = None

    def _messages(self, message, history):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a non-empty message")
        messages = _history_messages(history)
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": message.strip()})
        return messages

    def generate(self, message, history, max_new_tokens=256, temperature=0.7, top_p=0.9,
                 *, session_id=None, token_callback=None, cancel_event=None):
        """Generate one reply and return text plus token-level stop information."""
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        from . import full, qwen
        from kai_model.hf_compat import CACHE_NAME, cache_kw, output_cache

        # Gradio sliders preprocess integral values as floats. Normalize those
        # before passing the limit to Transformers, while rejecting fractions.
        if (isinstance(max_new_tokens, float) and math.isfinite(max_new_tokens)
                and max_new_tokens.is_integer()):
            max_new_tokens = int(max_new_tokens)
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature < 0):
            raise ValueError("temperature must be a finite non-negative number")
        if (isinstance(top_p, bool) or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p) or not 0 < top_p <= 1):
            raise ValueError("top_p must be a finite number in (0, 1]")

        start = time.perf_counter()
        messages = self._messages(message, history)
        rendered = qwen.render_prompt(self.tokenizer, messages)
        # Gradio can receive retries or multiple browser sessions. Model generation
        # is stateful for some KAI features, so never run two forwards concurrently.
        with self._lock:
            # Invalidate on session change, edits, retry, cancellation/errors, or
            # an expired slot. This also releases GPU storage before a cold run.
            previous, self._prefix_cache = self._prefix_cache, None
            inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.device)
            prefix_enabled = (self.prefix_cache_enabled and isinstance(session_id, str) and bool(session_id)
                              and bool(inputs["attention_mask"].all()))
            prompt_ids = tuple(inputs["input_ids"][0].tolist()) if prefix_enabled else ()
            stable_length = _stable_prefix(self.tokenizer, messages, prompt_ids) if prefix_enabled else 0
            cache, reused = None, 0
            if (prefix_enabled and previous is not None and previous.session_id == session_id
                    and time.monotonic() - previous.saved_at <= 300
                    and 0 < len(previous.ids) < stable_length
                    and previous.ids == prompt_ids[:len(previous.ids)]
                    and previous.cache.get_seq_length() == len(previous.ids)):
                cache, reused = previous.cache, len(previous.ids)
            del previous
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('Chat generation was cancelled')

            prompt_tokens = inputs["input_ids"].shape[1]
            context = getattr(self.model.config, "max_position_embeddings", None)
            if context is not None and prompt_tokens + max_new_tokens > context:
                raise ValueError(
                    f"Prompt ({prompt_tokens:,} tokens) plus max new tokens ({max_new_tokens:,}) "
                    f"exceeds the model context ({context:,}); shorten the history or lower the limit")

            try:
                _check_generation_memory(self.model, self.device, prompt_tokens, prompt_tokens + max_new_tokens)
            except ValueError:
                if cache is None:
                    raise
                # The conservative estimate includes the full request cache.
                # Try a cold run after giving back the old cache allocation.
                cache, reused = None, 0
                _check_generation_memory(self.model, self.device, prompt_tokens, prompt_tokens + max_new_tokens)
            stops = [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
            config_options = dict(
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                # KAI features keep request-local caches even when training/RL
                # conservatively disables caching through ``_kai_no_cache``.
                use_cache=True,
                num_beams=1,
                num_return_sequences=1,
                eos_token_id=stops,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if temperature > 0:
                config_options.update(temperature=temperature, top_k=0, top_p=top_p)
            config = GenerationConfig(**config_options)
            progress = _TokenProgress(self.tokenizer, start, token_callback)
            generate_options = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                    generation_config=config, streamer=progress)
            if prefix_enabled:
                config.return_dict_in_generate = True
            if cancel_event is not None:
                class _Cancelled(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        return cancel_event.is_set()

                generate_options["stopping_criteria"] = StoppingCriteriaList([_Cancelled()])
            snapshot = None
            torch.manual_seed(self.seed)
            try:
                with torch.inference_mode(), full.precision(self.model):
                    if prefix_enabled and stable_length > reused and (reused or stable_length >= 128):
                        # Short, cold prompts go straight through native
                        # generate: avoid an extra model pass and state clone
                        # before their first token. On longer/warm prompts a
                        # checkpoint at a completed message survives normal
                        # history re-rendering. The generation suffix is still
                        # produced by the actual Transformers generate().
                        stage_ids = inputs["input_ids"][:, reused:stable_length]
                        state = self.model(input_ids=stage_ids,
                                           attention_mask=inputs["attention_mask"][:, :stable_length],
                                           use_cache=True, logits_to_keep=1, **cache_kw(cache))
                        cache = output_cache(state)
                        del state
                        if cache is not None and cache.get_seq_length() == stable_length:
                            # Keep one independent stable state while generate
                            # mutates the live cache. Avoid extra allocation on
                            # a tight GPU; a valid final cache remains a fallback.
                            can_copy = True
                            if self.device.type == 'cuda':
                                spare = torch.cuda.mem_get_info(self.device)[0]
                                spare += max(0, torch.cuda.memory_reserved(self.device) -
                                             torch.cuda.memory_allocated(self.device))
                                can_copy = (generation_memory_bytes(self.model, prompt_tokens, prompt_tokens + max_new_tokens)
                                            + generation_memory_bytes(self.model, 0, stable_length)) < spare
                            if can_copy:
                                try:
                                    snapshot = _copy_prefix_cache(cache)
                                except (torch.cuda.OutOfMemoryError, TypeError):
                                    snapshot = None
                    if cache is not None:
                        generate_options[CACHE_NAME] = cache
                    output = self.model.generate(**generate_options)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError('Not enough GPU memory for this conversation. Shorten history or the generation '
                                   'limit, choose SDPA or a lower --dtype.') from error
            sequences = output.sequences if prefix_enabled else output
            generated = sequences[0, prompt_tokens:].tolist()
            cancelled = cancel_event is not None and cancel_event.is_set()
            stop = "cancelled" if cancelled else "eos" if generated and generated[-1] in stops else "limit"
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            if prefix_enabled and not cancelled:
                completed_cache = snapshot if snapshot is not None else output_cache(output)
                if completed_cache is not None:
                    length = completed_cache.get_seq_length()
                    # Generation usually returns the cache before its final
                    # sampled token. Bind it to exactly that many actual IDs,
                    # not the string that Gradio presents after decoding.
                    ids = prompt_ids + tuple(generated)
                    if 0 < length < len(ids):
                        self._prefix_cache = _PrefixCache(session_id, ids[:length], completed_cache, time.monotonic())
        return ChatReply(text=text, prompt_tokens=prompt_tokens, generated_tokens=len(generated), stop=stop,
                         first_token_seconds=progress.first_token_seconds, elapsed_seconds=time.perf_counter()-start,
                         reused_prefix_tokens=reused, token_ids=tuple(generated))

    def reply(self, message, history, max_new_tokens=256, temperature=0.7, top_p=0.9):
        """Blocking adapter returning only the assistant text."""
        return self.generate(message, history, max_new_tokens, temperature, top_p).text

    def stream_reply(self, message, history, max_new_tokens=256, temperature=0.7, top_p=0.9, *, session_id=None):
        """Yield cumulative text as actual tokens arrive; stop the worker on UI cancellation."""
        events = SimpleQueue()
        cancelled = threading.Event()

        def worker():
            try:
                result = self.generate(message, history, max_new_tokens, temperature, top_p,
                                       session_id=session_id, token_callback=lambda text: events.put(('text', text)),
                                       cancel_event=cancelled)
                events.put(('done', result))
            except BaseException as error:
                events.put(('error', error))

        thread = threading.Thread(target=worker, name='kai-chat-generation', daemon=True)
        thread.start()
        previous, kind, completed = None, None, False
        try:
            while True:
                kind, value = events.get()
                if kind == 'error':
                    raise value
                if kind == 'done':
                    if value.text != previous or previous is None:
                        yield value.text
                    ttft = f'{value.first_token_seconds:.2f}s' if value.first_token_seconds is not None else 'n/a'
                    tps = value.decode_tokens_per_second
                    rate = f'{tps:.2f} tok/s' if tps is not None else 'n/a'
                    completed = True
                    print(f'KAI chat | first token {ttft} | decode {rate} | total {value.elapsed_seconds:.2f}s | '
                          f'{value.generated_tokens} generated tokens | {value.reused_prefix_tokens}/{value.prompt_tokens} '
                          f'prompt tokens reused | {value.stop}', flush=True)
                    return
                if value != previous:
                    yield value
                    previous = value
        finally:
            cancelled.set()
            thread.join()
            # Cancellation can occur while the final event waits in the queue.
            # Do not retain its just-published cache when the browser never
            # consumed the completed response.
            if not completed:
                with self._lock:
                    entry = self._prefix_cache
                    if entry is not None and entry.session_id == session_id:
                        self._prefix_cache = None


def _verify_tokenizer(signature, tokenizer):
    from .evaluate import verify_tokenizer

    verify_tokenizer(signature, tokenizer)


def _verify_local_snapshot(signature):
    from .evaluate import verify_snapshot_metadata

    verify_snapshot_metadata(signature)


def load_chat(checkpoint, device="auto", *, system_prompt=None, seed=42, dtype="auto", attention_backend="sdpa",
              prefix_cache=True, parallelism="single"):
    """Load only checkpoint weights and the pinned configuration/tokenizer."""
    from . import evaluate, qwen

    checkpoint = evaluate.resolve_checkpoint(checkpoint)
    state = evaluate.load_checkpoint(checkpoint)
    signature = state["signature"]
    _verify_local_snapshot(signature)
    tokenizer = qwen.load_tokenizer(signature["model"], signature.get("revision"))
    _verify_tokenizer(signature, tokenizer)
    device = evaluate.resolve_device(device)
    def load_model():
        return evaluate.load_evaluation_model(state, device, dtype=dtype, attention_backend=attention_backend)

    if parallelism == "single":
        model, report = load_model(), {"requested": "single", "selected": "single"}
    else:
        from .chat_parallel import load_chat_model

        if parallelism == "auto":
            print("KAI chat | auto parallelism: calibrating actual generation when two CUDA GPUs are available...",
                  flush=True)
        model, report = load_chat_model(load_model, device=device, mode=parallelism,
                                        pad_token_id=tokenizer.pad_token_id)
    trained_context = signature.get('max_length') or (signature.get('validation') or {}).get('max_length')
    return CheckpointChat(model, tokenizer, device=device, system_prompt=system_prompt, seed=seed,
                          checkpoint=checkpoint, step=state["step"], model_id=signature["model"],
                          trained_context=trained_context, prefix_cache=prefix_cache, parallel_report=report)


def gradio_module():
    try:
        import gradio
    except ImportError as error:
        raise RuntimeError(
            "Gradio is not installed. Run: uv pip install -r training/requirements-chat.txt") from error
    return gradio


def build_ui(chat, *, max_new_tokens=256, temperature=0.7, top_p=0.9):
    gr = gradio_module()
    limit = gr.Slider(1, 4096, value=max_new_tokens, step=1, label="Max new tokens")
    temp = gr.Slider(0.0, 2.0, value=temperature, step=0.05, label="Temperature (0 = greedy)")
    nucleus = gr.Slider(0.05, 1.0, value=top_p, step=0.05, label="Top-p")
    source = chat.checkpoint.name if chat.checkpoint is not None else "checkpoint"
    step = f" · step {chat.step}" if chat.step is not None else ""
    model = f" · {chat.model_id}" if chat.model_id else ""
    trained = getattr(chat, 'trained_context', None)
    context_note = f' · training window {trained:,} tokens (longer context not validated)' if trained else ''
    report = getattr(chat, 'parallel_report', {})
    parallel_note = f" · {report.get('selected', 'single')} mode"
    if 'single' in report and 'dual' in report:
        single = report['single']['median_end_to_end_tps']
        dual = report['dual']['median_end_to_end_tps']
        single_decode = report['single']['median_decode_tps']
        dual_decode = report['dual']['median_decode_tps']
        parallel_note += (f' (measured single/dual: end-to-end {single:.2f}/{dual:.2f} tok/s; '
                          f'decode {single_decode:.2f}/{dual_decode:.2f} tok/s)')
    def stream(message, history, token_limit, sampling_temperature, sampling_top_p, request):
        yield from chat.stream_reply(message, history, token_limit, sampling_temperature, sampling_top_p,
                                     session_id=getattr(request, 'session_hash', None))

    # Request is injected by Gradio, never provided as a user-facing control.
    # Set the real class here (the optional dependency is loaded lazily).
    stream.__annotations__['request'] = gr.Request
    return gr.ChatInterface(
        fn=stream,
        title="KAI Checkpoint Chat",
        description=f"`{source}`{step}{model} · {chat.device}{context_note}{parallel_note} · streaming replies; "
                    "latency and token rate are logged in the launch terminal.",
        additional_inputs=[limit, temp, nucleus],
        examples=[["你好，請用臺灣繁體中文簡短介紹自己。", max_new_tokens, temperature, top_p]],
        concurrency_limit=1,
        flagging_mode="never",
        analytics_enabled=False,
        api_visibility="private",
    )


def run(args, *, checkpoint):
    gradio_module()  # Fail before downloading or allocating model weights.
    chat = load_chat(checkpoint, args.device, system_prompt=args.system_prompt, seed=args.seed,
                     dtype=args.dtype, attention_backend=args.attention_backend, prefix_cache=not args.no_prefix_cache,
                     parallelism=args.parallelism)
    interface = build_ui(chat, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, top_p=args.top_p)
    print(f"KAI chat | checkpoint={chat.checkpoint} step={chat.step} "
          f"model={chat.model_id} device={chat.device}", flush=True)
    if hasattr(chat, 'parallel_report'):
        print("KAI chat | parallelism " + json.dumps(chat.parallel_report, sort_keys=True), flush=True)
    if hasattr(chat, 'model'):
        from .qwen import gdn_kernel_versions

        storage = chat.model.model.embed_tokens.weight.dtype
        print(f"KAI chat | weights {storage} | attention {args.attention_backend} | "
              f"local GDN packages {gdn_kernel_versions() or 'none (PyTorch fallback)'}", flush=True)
    print(f"KAI chat | http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    interface.launch(server_name=args.host, server_port=args.port, share=args.share)
    return interface


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from .evaluate import resolve_checkpoint

        checkpoint = resolve_checkpoint(args.checkpoint)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    try:
        return run(args, checkpoint=checkpoint)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError,
            FloatingPointError, EOFError) as error:
        parser.exit(1, f"kai chat: {error}\n")


if __name__ == "__main__":
    main()
