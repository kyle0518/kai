"""Shared text-only Qwen3.5 loading and inference prompt for SFT and evaluation."""
from pathlib import Path

MODEL_ID = 'Qwen/Qwen3.5-2B'
MODEL_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'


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


def load_tokenizer(model=MODEL_ID, revision=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=revision_for(model, revision), trust_remote_code=False)
    if not tokenizer.chat_template or tokenizer.eos_token != '<|im_end|>' or tokenizer.pad_token_id is None:
        raise ValueError('Expected the Qwen3.5 chat tokenizer, including its template, EOS and PAD tokens')
    return tokenizer


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_model(model=MODEL_ID, revision=None, *, dtype):
    from transformers import Qwen3_5ForCausalLM

    # Load the language backbone only. Avoid optional GPU-only kernels on TPU.
    base, info = Qwen3_5ForCausalLM.from_pretrained(
        model, revision=revision_for(model, revision), dtype=dtype,
        use_safetensors=True, use_kernels=False, attn_implementation='eager',
        output_loading_info=True)
    for field in ('missing_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(field):
            raise ValueError(f'Incomplete Qwen3.5 text weights: {field}={info[field]}')
    return base
