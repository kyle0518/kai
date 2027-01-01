"""Interactive Gradio chat for a saved full-parameter KAI checkpoint.

The command module stays stdlib-only at import time. PyTorch, Transformers and
Gradio are loaded only after argument parsing so ``kai chat --help`` remains a
lightweight offline operation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import threading


@dataclass(frozen=True)
class ChatReply:
    """Generated text plus token-level stop information for tests and callers."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    stop: str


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
                 checkpoint=None, step=None, model_id=None, trained_context=None):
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

    def _messages(self, message, history):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a non-empty message")
        messages = _history_messages(history)
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": message.strip()})
        return messages

    def generate(self, message, history, max_new_tokens=256, temperature=0.7, top_p=0.9):
        """Generate one reply and return text plus token-level stop information."""
        import torch
        from transformers import GenerationConfig

        from . import full, qwen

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

        messages = self._messages(message, history)
        rendered = qwen.render_prompt(self.tokenizer, messages)
        # Gradio can receive retries or multiple browser sessions. Model generation
        # is stateful for some KAI features, so never run two forwards concurrently.
        with self._lock:
            inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.device)
            prompt_tokens = inputs["input_ids"].shape[1]
            context = getattr(self.model.config, "max_position_embeddings", None)
            if context is not None and prompt_tokens + max_new_tokens > context:
                raise ValueError(
                    f"Prompt ({prompt_tokens:,} tokens) plus max new tokens ({max_new_tokens:,}) "
                    f"exceeds the model context ({context:,}); shorten the history or lower the limit")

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
            torch.manual_seed(self.seed)
            try:
                with torch.inference_mode(), full.precision(self.model):
                    output = self.model.generate(
                        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        generation_config=config)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError('Not enough GPU memory for this conversation. Shorten history or the generation '
                                   'limit, choose SDPA or a lower --dtype.') from error
            generated = output[0, prompt_tokens:].tolist()
            stop = "eos" if generated and generated[-1] in stops else "limit"
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return ChatReply(text=text, prompt_tokens=prompt_tokens,
                         generated_tokens=len(generated), stop=stop)

    def reply(self, message, history, max_new_tokens=256, temperature=0.7, top_p=0.9):
        """Gradio adapter returning only the assistant text."""
        return self.generate(message, history, max_new_tokens, temperature, top_p).text


def _verify_tokenizer(signature, tokenizer):
    from .evaluate import verify_tokenizer

    verify_tokenizer(signature, tokenizer)


def _verify_local_snapshot(signature):
    from .evaluate import verify_snapshot_metadata

    verify_snapshot_metadata(signature)


def load_chat(checkpoint, device="auto", *, system_prompt=None, seed=42, dtype="auto", attention_backend="sdpa"):
    """Load only checkpoint weights and the pinned configuration/tokenizer."""
    from . import evaluate, qwen

    checkpoint = evaluate.resolve_checkpoint(checkpoint)
    state = evaluate.load_checkpoint(checkpoint)
    signature = state["signature"]
    _verify_local_snapshot(signature)
    tokenizer = qwen.load_tokenizer(signature["model"], signature.get("revision"))
    _verify_tokenizer(signature, tokenizer)
    device = evaluate.resolve_device(device)
    model = evaluate.load_evaluation_model(state, device, dtype=dtype, attention_backend=attention_backend)
    trained_context = signature.get('max_length') or (signature.get('validation') or {}).get('max_length')
    return CheckpointChat(model, tokenizer, device=device, system_prompt=system_prompt, seed=seed,
                          checkpoint=checkpoint, step=state["step"], model_id=signature["model"],
                          trained_context=trained_context)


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
    return gr.ChatInterface(
        fn=chat.reply,
        title="KAI Checkpoint Chat",
        description=f"`{source}`{step}{model} · {chat.device}{context_note}",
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
                     dtype=args.dtype, attention_backend=args.attention_backend)
    interface = build_ui(chat, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, top_p=args.top_p)
    print(f"KAI chat | checkpoint={chat.checkpoint} step={chat.step} "
          f"model={chat.model_id} device={chat.device}", flush=True)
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
