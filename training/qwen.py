"""Shared text-only Qwen3.5 loading and inference prompt for SFT and evaluation."""
import os
from pathlib import Path
import re

MODEL_ID = 'Qwen/Qwen3.5-2B'
MODEL_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
BASE_ID = 'Qwen/Qwen3.5-2B-Base'
BASE_REVISION = 'b1485b2fa6dfa1287294f269f5fb618e03d52d7c'


# Official Dense training snapshots.  These pins let planning and training
# resolve depth without downloading weights; explicit overrides still use Hub.
REVISIONS = {
    'Qwen/Qwen3.5-0.8B': '2fc06364715b967f1860aea9cf38778875588b17',
    'Qwen/Qwen3.5-0.8B-Base': 'dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',
    'Qwen/Qwen3.5-4B': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    'Qwen/Qwen3.5-4B-Base': '1001bb4d826a52d1f399e183466143f4da7b741b',
    'Qwen/Qwen3.5-9B': 'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
    'Qwen/Qwen3.5-9B-Base': '68c46c4b3498877f3ef123c856ecfde50c39f404',
    'Qwen/Qwen3.5-27B': '81a287ca484a5e71148f5beb7f367bb5286d70f9',
    MODEL_ID: MODEL_REVISION,
    BASE_ID: BASE_REVISION,
}

# Depth, hidden width, attention heads, KV heads, DeltaNet value heads,
# dense FFN width; the final two compatibility fields remain zero here.
SHAPES = {
    '0.8B': (24, 1024, 8, 2, 16, 3584, 0, 0),
    '2B': (24, 2048, 8, 2, 16, 6144, 0, 0),
    '4B': (32, 2560, 16, 4, 32, 9216, 0, 0),
    '9B': (32, 4096, 16, 4, 32, 12288, 0, 0),
    '27B': (64, 5120, 24, 4, 48, 17408, 0, 0),
}


def size_key(model):
    return str(model).removeprefix('Qwen/Qwen3.5-').removesuffix('-Base')


def text_classes(model_type):
    if model_type == 'qwen3_5_text':
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        return Qwen3_5TextConfig, Qwen3_5ForCausalLM
    raise ValueError('This scoped trainer supports the Qwen3.5 Dense text backbone only')


def pinned_text_config(model=MODEL_ID):
    size = size_key(model)
    depth, hidden, heads, kv, values, width, _reserved, _top = SHAPES[size]
    config_cls, _ = text_classes('qwen3_5_text')
    return config_cls(
        vocab_size=248320, hidden_size=hidden, num_hidden_layers=depth, eos_token_id=248044,
        full_attention_interval=4, mlp_only_layers=[], mamba_ssm_dtype='float32',
        num_attention_heads=heads, num_key_value_heads=kv, head_dim=256,
        layer_types=(['linear_attention'] * 3 + ['full_attention']) * (depth // 4),
        linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=values,
        tie_word_embeddings=size in ('0.8B', '2B', '4B'),
        max_position_embeddings=262144, attn_output_gate=True, rms_norm_eps=1e-6,
        mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
        rope_parameters={'rope_type': 'default', 'rope_theta': 1e7, 'partial_rotary_factor': .25,
                         'mrope_interleaved': True, 'mrope_section': [11, 11, 10]},
        intermediate_size=width)


def text_config(model, pin):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model, revision=pin, trust_remote_code=False)
    text = config.get_text_config()
    text_classes(text.model_type)
    if getattr(config, 'quantization_config', None) or getattr(text, 'quantization_config', None):
        raise ValueError('Full training needs original Qwen3.5 weights, not a prequantized snapshot')
    return text


def config_for_model(model, revision=None):
    """Resolve the selected Dense model's text config for layout planning."""
    pin = revision_for(model, revision)
    if pin is not None and REVISIONS.get(str(model)) == pin:
        return pinned_text_config(model)
    return text_config(model, pin)


def revision_for(model, revision=None):
    if Path(model).is_dir():
        if revision:
            raise ValueError('Use a local snapshot directory OR a Hub revision, not both')
        return None
    if str(model) in REVISIONS:
        return revision or REVISIONS[str(model)]
    if not revision:
        raise ValueError('Specify --revision for other Hub models, or supply a local directory')
    return revision


def is_revision_commit(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{40}', value) is not None


def training_revision(model, revision=None):
    """Resolve a fresh Hub start to an immutable commit; do not use a mutable ref for training."""
    revision = revision_for(model, revision)
    if revision is None:
        return None
    if is_revision_commit(revision):
        return revision.lower()
    if 'LOCAL_RANK' in os.environ:
        raise ValueError('Pass an immutable --revision commit with torchrun, or launch with --nproc')
    from huggingface_hub import HfApi

    commit = HfApi().model_info(str(model), revision=revision, timeout=15).sha
    if not is_revision_commit(commit):
        raise ValueError(f'Cannot pin {model}@{revision}: Hub did not return a commit SHA')
    return commit.lower()


def load_tokenizer(model=MODEL_ID, revision=None):
    from transformers import AutoTokenizer

    pin = revision_for(model, revision)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=pin, trust_remote_code=False)
    if tokenizer.eos_token == '<|endoftext|>' and (
            str(model).endswith('-Base') or Path(model).is_dir()):
        # The official Base uses the document EOS, but its existing chat template
        # closes assistant turns with im_end. Preserve the vocabulary and the PAD.
        if (tokenizer.convert_tokens_to_ids('<|endoftext|>') != 248044
                or tokenizer.convert_tokens_to_ids('<|im_end|>') != 248046):
            raise ValueError('Pinned Qwen3.5 Base tokenizer IDs did not match')
        tokenizer.eos_token = '<|im_end|>'
    if not tokenizer.chat_template or tokenizer.eos_token != '<|im_end|>' or tokenizer.pad_token_id is None:
        raise ValueError('Expected the Qwen3.5 chat tokenizer, including its template, EOS and PAD tokens')
    return tokenizer


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_model(model=MODEL_ID, revision=None, *, dtype, attention_backend='eager'):
    pin = revision_for(model, revision)
    config = text_config(model, pin)
    _, causal_lm = text_classes(config.model_type)

    # Load only the language backbone; never fetch executable kernels from the Hub.
    base, info = causal_lm.from_pretrained(
        model, revision=pin, dtype=dtype,
        use_safetensors=True, use_kernels=False, attn_implementation=attention_backend,
        output_loading_info=True)
    for field in ('missing_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(field):
            raise ValueError(f'Incomplete Qwen3.5 text weights: {field}={info[field]}')
    return base


def gdn_kernel_versions():
    """Report local packages separately from whether their CUDA kernels actually work."""
    from importlib.metadata import PackageNotFoundError, version

    installed = {}
    for name in ('flash-linear-attention', 'fla-core', 'causal-conv1d'):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            pass
    return installed


def probe_gdn_kernels(device, dtype):
    """Try local Gated DeltaNet forward/backward operators before expensive training."""
    import torch

    if device.type != 'cuda':
        raise ValueError('Gated DeltaNet kernel probes require CUDA')
    try:
        from causal_conv1d import causal_conv1d_fn
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError('Gated DeltaNet fast kernels need compatible flash-linear-attention '
                           'and causal-conv1d installs; see docs/attention.md') from error

    def example(shape, *, start=-0.2, end=0.2, grad=True, precision=dtype):
        from math import prod
        return (torch.linspace(start, end, prod(shape), device=device, dtype=torch.float32)
                .reshape(shape).to(precision).requires_grad_(grad))

    try:
        with torch.cuda.device(device), torch.enable_grad():
            # Exercise Qwen3.5-2B's real head and channel widths, not a toy head.
            shape = (1, 64, 16, 128)  # batch, sequence, heads, channels
            query, key, value = (example(shape) for _ in range(3))
            gates = example(shape[:-1], start=-0.5, end=-0.1, precision=torch.float32)
            beta = example(shape[:-1], start=0.2, end=0.8)
            out, _ = chunk_gated_delta_rule(query, key, value, g=gates, beta=beta,
                                            use_qk_l2norm_in_kernel=True)
            # Q, K and V occupy 3 * 16 heads of width 128 at the input to the convolution.
            channels = 3 * 16 * 128
            x = example((1, 64, channels), grad=False).transpose(1, 2).requires_grad_()
            weight = example((channels, 4))
            conv = causal_conv1d_fn(x, weight, activation='silu')
            loss = out.float().square().mean() + conv.float().square().mean()
            loss.backward()
            if not torch.isfinite(loss).item() or any(
                    p.grad is None or not torch.isfinite(p.grad).all().item()
                    for p in (query, key, value, gates, beta, x, weight)):
                raise RuntimeError('non-finite output or missing/non-finite gradient')
    except Exception as error:
        raise RuntimeError(f'Gated DeltaNet CUDA forward/backward failed on {device}: {error}') from error
