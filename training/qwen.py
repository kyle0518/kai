"""Shared text-only Qwen3.5 loading and inference prompt for SFT and evaluation."""
import os
from pathlib import Path
import re

MODEL_ID = 'Qwen/Qwen3.5-2B'
MODEL_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
BASE_ID = 'Qwen/Qwen3.5-2B-Base'
BASE_REVISION = 'b1485b2fa6dfa1287294f269f5fb618e03d52d7c'


def revision_for(model, revision=None):
    if Path(model).is_dir():
        if revision:
            raise ValueError('Use a local snapshot directory OR a Hub revision, not both')
        return None
    if str(model) == MODEL_ID:
        return revision or MODEL_REVISION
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
    if str(model) == BASE_ID and pin == BASE_REVISION:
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
    from transformers import Qwen3_5ForCausalLM

    # Load only the language backbone; never fetch executable kernels from the Hub.
    base, info = Qwen3_5ForCausalLM.from_pretrained(
        model, revision=revision_for(model, revision), dtype=dtype,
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
