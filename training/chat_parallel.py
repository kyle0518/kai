"""Opt-in two-card inference for Qwen3.5 Dense / KAI.

Shard the intermediate channels of the SwiGLU MLP (including second-visit
Loop LoRA) and vocabulary projection. Both cards do work on the *same* token;
attention, GDN, caches, residuals, PLE, LastKV and scheduling stay on the
primary device. This is partial tensor parallelism, not layer placement and
not a two-session replica. Transfer and launch overhead can outweigh the
memory-bandwidth benefit, especially on small models and PCIe-only GPUs.
"""
from __future__ import annotations

import gc
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from kai_model.loop_lora import LoopProjection, _active_layer
from kai_model.hf_compat import cache_kw, output_cache


def _frozen(value, device):
    return nn.Parameter(value.detach().to(device=device, copy=True,
                                          memory_format=torch.contiguous_format),
                        requires_grad=False)


class _ProjectionShard(nn.Module):
    """Slice an output (column-parallel) or input (row-parallel) projection."""

    def __init__(self, projection, start, end, *, input_split, device):
        super().__init__()
        if projection.bias is not None or type(projection) not in (nn.Linear, LoopProjection):
            raise ValueError('Dual inference requires ordinary bias-free Qwen Dense projections')
        if input_split:
            weight = projection.weight[:, start:end]
        else:
            weight = projection.weight[start:end, :]
        self.weight = _frozen(weight, device)
        self.layer_key = None
        if isinstance(projection, LoopProjection):
            self.layer_key = projection.kai_layer_key
            a, b = projection.kai_lora_a.weight, projection.kai_lora_b.weight
            self.lora_a = _frozen(a[:, start:end] if input_split else a, device)
            self.lora_b = _frozen(b if input_split else b[start:end, :], device)

    def forward(self, x):
        result = F.linear(x, self.weight)
        # For row-parallel down_proj, the sum of both local BA contributions
        # equals the original BA application; FP16 rounding can differ.
        if self.layer_key is not None and _active_layer.get() is self.layer_key:
            result = result + F.linear(F.linear(x, self.lora_a), self.lora_b)
        return result


class _MLPShard(nn.Module):
    def __init__(self, mlp, start, end, device):
        super().__init__()
        self.act_fn = mlp.act_fn
        self.gate_proj = _ProjectionShard(mlp.gate_proj, start, end, input_split=False, device=device)
        self.up_proj = _ProjectionShard(mlp.up_proj, start, end, input_split=False, device=device)
        self.down_proj = _ProjectionShard(mlp.down_proj, start, end, input_split=True, device=device)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _concurrent(local, remote, x, secondary, stream):
    """Launch remote CUDA work, then local work; join only before aggregation."""
    if x.device == secondary:  # CPU fixture path; public loader requires two CUDA devices.
        return local(x), remote(x)
    primary_stream = torch.cuda.current_stream(x.device)
    with torch.cuda.stream(stream):
        # Cross-device Tensor.to performs the stream-ordered peer copy. Both
        # devices' current streams retain dependency on the produced input.
        remote_input = x.to(secondary, non_blocking=True)
        remote_output = remote(remote_input)
    local_output = local(x)
    primary_stream.wait_stream(stream)
    with torch.cuda.stream(stream):
        # Specify the producing stream so no default-stream race on device 1.
        returned = remote_output.to(x.device, non_blocking=True)
    return local_output, returned


class ParallelMLP(nn.Module):
    """Complete per-device intermediate slices; only hidden-size updates join."""

    def __init__(self, mlp, secondary, stream=None):
        super().__init__()
        primary = mlp.gate_proj.weight.device
        width = mlp.gate_proj.weight.shape[0]
        if width < 2 or mlp.up_proj.weight.shape[0] != width or mlp.down_proj.weight.shape[1] != width:
            raise ValueError('Invalid Qwen Dense MLP dimensions for two-way sharding')
        cut = (width + 1) // 2
        self.local = _MLPShard(mlp, 0, cut, primary)
        self.remote = _MLPShard(mlp, cut, width, secondary)
        self.secondary = torch.device(secondary)
        self.stream = stream
        self.eval()

    def forward(self, x):
        first, second = _concurrent(self.local, self.remote, x, self.secondary, self.stream)
        return first + second


class ParallelLMHead(nn.Module):
    """Partition vocabulary computation while preserving the checkpoint tie.

    The original weight stays on the primary GPU for tied embedding lookups.
    Only the second vocabulary slice is copied to the other GPU. Retaining
    the original weight also avoids mutating Transformers' tied-weight API.
    This part improves bandwidth opportunity, not memory fit.
    """

    def __init__(self, head, secondary, stream=None):
        super().__init__()
        if type(head) is not nn.Linear or head.bias is not None or head.weight.shape[0] < 2:
            raise ValueError('Dual inference requires the original bias-free language head')
        self.weight = head.weight
        self.out_features, self.in_features = self.weight.shape
        self.cut = (self.out_features + 1) // 2
        self.remote_weight = _frozen(self.weight[self.cut:, :], secondary)
        self.secondary = torch.device(secondary)
        self.stream = stream
        self.eval()

    def _first(self, x):
        return F.linear(x, self.weight[:self.cut, :])

    def _second(self, x):
        return F.linear(x, self.remote_weight)

    def forward(self, x):
        first, second = _concurrent(self._first, self._second, x, self.secondary, self.stream)
        return torch.cat((first, second), dim=-1)


def _preflight(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

    if model.config.model_type != 'qwen3_5_text':
        raise ValueError('Dual inference supports Qwen3.5 Dense text models only')
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Dual inference is restricted to frozen eval-mode models')
    if getattr(model, '_kai_qat', False):
        raise ValueError('Dual inference does not support QAT weight simulation')
    if getattr(model, '_kai_chat_parallel', False):
        raise ValueError('Model was already sharded for dual inference')
    primary = model.model.embed_tokens.weight.device
    head = model.lm_head
    if type(head) is not nn.Linear or head.bias is not None or head.weight.device != primary:
        raise ValueError('Dual inference requires the original bias-free primary-device language head')
    if head.weight.shape[0] < 2:
        raise ValueError('Invalid vocabulary width for dual inference')
    remote_bytes = (head.weight.shape[0] // 2) * head.weight.shape[1] * head.weight.element_size()
    largest_local = 0
    for layer in model.model.layers:
        mlp = layer.mlp
        if type(mlp) is not Qwen3_5MLP:
            raise ValueError('Dual inference requires original Qwen3.5 Dense MLPs')
        width = mlp.gate_proj.weight.shape[0]
        if width < 2 or mlp.up_proj.weight.shape[0] != width or mlp.down_proj.weight.shape[1] != width:
            raise ValueError('Invalid Qwen Dense MLP dimensions for two-way sharding')
        local_bytes = 0
        for projection, input_split in ((mlp.gate_proj, False), (mlp.up_proj, False),
                                        (mlp.down_proj, True)):
            if type(projection) not in (nn.Linear, LoopProjection) or projection.bias is not None:
                raise ValueError('Unsupported dual-inference projection')
            weight = projection.weight
            if weight.device != primary:
                raise ValueError('Dual inference starts from a single-device checkpoint model')
            rows, cols = weight.shape
            dim = cols if input_split else rows
            other = rows if input_split else cols
            remote_bytes += dim // 2 * other * weight.element_size()
            local_bytes += (dim + 1) // 2 * other * weight.element_size()
            if isinstance(projection, LoopProjection):
                a, b = projection.kai_lora_a.weight, projection.kai_lora_b.weight
                if input_split:
                    remote_bytes += (a.shape[1] // 2 * a.shape[0]) * a.element_size() + b.numel() * b.element_size()
                    local_bytes += ((a.shape[1] + 1) // 2 * a.shape[0]) * a.element_size() + b.numel() * b.element_size()
                else:
                    remote_bytes += a.numel() * a.element_size() + (b.shape[0] // 2 * b.shape[1]) * b.element_size()
                    local_bytes += a.numel() * a.element_size() + ((b.shape[0] + 1) // 2 * b.shape[1]) * b.element_size()
        largest_local = max(largest_local, local_bytes)
    return primary, remote_bytes, largest_local


def _free_bytes(device):
    return (torch.cuda.mem_get_info(device)[0] +
            max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)))


def _split(model, secondary, *, cpu_fixture=False):
    """In-place conversion. A partially converted failed model must be discarded."""
    primary, remote_bytes, largest_local = _preflight(model)
    secondary = torch.device(secondary)
    if not cpu_fixture:
        if primary.type != 'cuda' or secondary.type != 'cuda' or primary == secondary:
            raise ValueError('Dual inference requires two distinct CUDA devices')
        if remote_bytes >= _free_bytes(secondary) or largest_local >= _free_bytes(primary):
            raise RuntimeError('Insufficient GPU memory to construct dual-inference shards')
        stream = torch.cuda.Stream(device=secondary)
    else:
        if primary.type != 'cpu' or secondary.type != 'cpu':
            raise ValueError('CPU fixture requires CPU devices')
        stream = None
    # Convert one MLP at a time to release the original matrices promptly.
    for layer in model.model.layers:
        layer.mlp = ParallelMLP(layer.mlp, secondary, stream)
    model.lm_head = ParallelLMHead(model.lm_head, secondary, stream)
    if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Dual inference lost the input/output weight tie')
    if not cpu_fixture:
        torch.cuda.synchronize(primary)
        torch.cuda.synchronize(secondary)
    model._kai_chat_parallel = True
    model._kai_chat_secondary = secondary
    return model


def _synchronize(model, primary):
    if primary.type == 'cuda':
        torch.cuda.synchronize(primary)
        if getattr(model, '_kai_chat_parallel', False):
            torch.cuda.synchronize(model._kai_chat_secondary)


def benchmark(model, device, *, pad_token_id, repeats=2, new_tokens=12):
    """Time complete fixed-length cached greedy generation, including prefill.

    No private prompt/history is used. Fresh caches, equal length and dtype,
    identical deterministic input, one warmup and device synchronization.
    Record both end-to-end and post-first-token rates, matching streamed UI.
    Keep one fixed, modest-length prompt and short decode for startup.
    """
    from transformers import GenerationConfig
    from . import full

    device = torch.device(device)
    if repeats < 1 or new_tokens < 2:
        raise ValueError('Invalid dual-inference benchmark dimensions')
    context = model.config.max_position_embeddings
    chunk = getattr(model.model, 'kai_lastkv_chunk_size', 0) or 0
    prompt_len = min(max(128, min(chunk + 16, 320)), context - new_tokens)
    if prompt_len < 2:
        raise ValueError('Context too short to calibrate dual inference')
    input_ids = torch.arange(1, prompt_len + 1, dtype=torch.long, device=device).unsqueeze(0)
    input_ids = input_ids.remainder(model.config.vocab_size)
    mask = torch.ones_like(input_ids)
    config = GenerationConfig(max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                              do_sample=False, num_beams=1, use_cache=True,
                              eos_token_id=None, pad_token_id=pad_token_id)
    class _TokenClock:
        # Transformers puts the prompt first, then one CPU token per generated
        # step. This mirrors its real Gradio streaming path (without decoding text).
        def __init__(self):
            self.prompt_seen = False
            self.times = []

        def put(self, tokens):
            if not self.prompt_seen:
                self.prompt_seen = True
                return
            if tokens.numel() != 1:
                raise RuntimeError('Expected batch-one streamed generation')
            self.times.append(time.perf_counter())

        def end(self):
            pass

    values, decode, first = [], [], []
    started = time.perf_counter()
    with torch.inference_mode(), full.precision(model):
        for trial in range(repeats + 1):
            _synchronize(model, device)
            tick = _TokenClock()
            start = time.perf_counter()
            output = model.generate(input_ids=input_ids, attention_mask=mask,
                                    generation_config=config, streamer=tick)
            _synchronize(model, device)
            duration = time.perf_counter() - start
            if output.shape != (1, prompt_len + new_tokens) or len(tick.times) != new_tokens:
                raise RuntimeError('Dual-inference benchmark did not generate the fixed token count')
            if trial:
                values.append(new_tokens / duration)
                decode.append((new_tokens - 1) / (tick.times[-1] - tick.times[0]))
                first.append(tick.times[0] - start)
            del output
    return dict(prompt_tokens=prompt_len, generated_tokens=new_tokens,
                repeats=repeats, end_to_end_tps=values, decode_tps=decode,
                first_token_seconds=first,
                median_end_to_end_tps=statistics.median(values),
                median_decode_tps=statistics.median(decode),
                median_first_token_seconds=statistics.median(first),
                calibration_seconds=time.perf_counter() - started)


def _witness(model, device):
    """Fixed token prefill plus one cache continuation, including LastKV if used."""
    from . import full

    chunk = getattr(model.model, 'kai_lastkv_chunk_size', 0) or 0
    length = min(max(16, min(chunk + 1, 320)), model.config.max_position_embeddings - 1)
    if length < 2:
        raise ValueError('Context too short for dual-inference correctness check')
    ids = torch.arange(1, length + 2, dtype=torch.long, device=device).unsqueeze(0)
    ids = ids.remainder(model.config.vocab_size)
    mask = torch.ones_like(ids)
    with torch.inference_mode(), full.precision(model):
        first = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                      use_cache=True, logits_to_keep=1)
        next_token = model(input_ids=ids[:, -1:], attention_mask=mask,
                           use_cache=True, logits_to_keep=1, **cache_kw(output_cache(first)))
        return torch.cat((first.logits, next_token.logits), dim=1).float().cpu()


def _parity(single, dual, dtype):
    """Reject nonfinite, drifted or top-token-changing candidates before timings."""
    atol, rtol = (5e-4, 5e-4) if dtype == torch.float32 else (5e-2, 2e-2)
    if single.shape != dual.shape:
        return dict(passed=False, reason='logits_shape_mismatch')
    finite = bool(torch.isfinite(single).all() and torch.isfinite(dual).all())
    close = finite and bool(torch.allclose(single, dual, atol=atol, rtol=rtol))
    greedy = finite and bool(torch.equal(single.argmax(dim=-1), dual.argmax(dim=-1)))
    return dict(passed=close and greedy, allclose=close, top_token_match=greedy,
                atol=atol, rtol=rtol,
                max_abs_delta=float((single - dual).abs().max()) if finite else None)


def select_dual(single, dual):
    """Require a 5% median gain and no overlap between measured trial ranges."""
    if any(single[field] != dual[field] for field in ('prompt_tokens', 'generated_tokens', 'repeats')):
        raise ValueError('Cannot compare different dual-inference workloads')
    for metric in ('end_to_end_tps', 'decode_tps'):
        old, new = single[metric], dual[metric]
        if dual['median_' + metric] < 1.05 * single['median_' + metric] or min(new) <= max(old):
            return False
    return True


def _secondary_device(device):
    if device.type != 'cuda' or torch.cuda.device_count() < 2:
        return None
    primary = torch.cuda.current_device() if device.index is None else device.index
    # Prefer a peer-capable device when there are more than two visible GPUs.
    choices = [i for i in range(torch.cuda.device_count()) if i != primary]
    choices.sort(key=lambda i: (not (torch.cuda.can_device_access_peer(primary, i)
                                    and torch.cuda.can_device_access_peer(i, primary)), i))
    return torch.device('cuda', choices[0])


def load_chat_model(load_model, *, device, mode='single', pad_token_id=None):
    """Load the chosen model and report whether dual actually proved faster.

    `auto` calibrates a real generation on exactly this checkpoint, only using
    dual when the measured end-to-end rates clear the conservative threshold.
    `dual` explicitly opts into the sharded candidate without a speed claim.
    No external data, network access, or model training is performed here.
    """
    if mode not in ('single', 'dual', 'auto'):
        raise ValueError('Chat parallelism must be single, dual, or auto')
    device = torch.device(device)
    start = time.perf_counter()
    if mode == 'single':
        model = load_model()
        return model, dict(requested=mode, selected='single', startup_seconds=time.perf_counter() - start)
    secondary = _secondary_device(device)
    if secondary is None:
        if mode == 'dual':
            raise ValueError('Dual inference requires two visible CUDA GPUs')
        model = load_model()
        return model, dict(requested=mode, selected='single', reason='two_cuda_gpus_unavailable',
                           startup_seconds=time.perf_counter() - start)
    model = load_model()
    primary = model.model.embed_tokens.weight.device
    report = dict(requested=mode, selected='single', primary=str(primary),
                  candidate=str(secondary), peer_access=bool(
                      torch.cuda.can_device_access_peer(primary.index, secondary.index)
                      and torch.cuda.can_device_access_peer(secondary.index, primary.index)))
    report['load_seconds'] = time.perf_counter() - start
    if mode == 'dual':
        _preflight(model)
        baseline_logits = _witness(model, primary)
        setup = time.perf_counter()
        _split(model, secondary)
        report['shard_setup_seconds'] = time.perf_counter() - setup
        candidate_logits = _witness(model, primary)
        compute_dtype = getattr(model, '_kai_amp', None) or model.model.embed_tokens.weight.dtype
        report['parity'] = _parity(baseline_logits, candidate_logits, compute_dtype)
        if not report['parity']['passed']:
            raise RuntimeError('Explicit dual inference failed cached-logit parity; use --parallelism single')
        report.update(selected='dual', reason='explicit_speed_unmeasured',
                      startup_seconds=time.perf_counter() - start)
        return model, report
    # Never accidentally select a candidate if validation or timing fails.
    try:
        _preflight(model)
        baseline_logits = _witness(model, primary)
        report['single'] = benchmark(model, primary, pad_token_id=pad_token_id)
    except (ValueError, RuntimeError, ImportError) as error:
        report['reason'] = f'single_precheck_or_calibration_failed: {error}'
        report['startup_seconds'] = time.perf_counter() - start
        return model, report
    try:
        setup = time.perf_counter()
        _split(model, secondary)
        report['shard_setup_seconds'] = time.perf_counter() - setup
        candidate_logits = _witness(model, primary)
        compute_dtype = getattr(model, '_kai_amp', None) or model.model.embed_tokens.weight.dtype
        report['parity'] = _parity(baseline_logits, candidate_logits, compute_dtype)
        if report['parity']['passed']:
            report['dual'] = benchmark(model, primary, pad_token_id=pad_token_id)
            if select_dual(report['single'], report['dual']):
                report.update(selected='dual', reason='measured_faster',
                              startup_seconds=time.perf_counter() - start)
                return model, report
            report['reason'] = 'dual_gain_not_confirmed'
        else:
            report['reason'] = 'dual_logit_parity_failed'
    except (ValueError, RuntimeError, ImportError) as error:
        report['reason'] = f'dual_candidate_failed: {error}'
    # Original model may have been partly sharded before a failure. Discard it
    # and reconstruct the exact checkpoint rather than using a mixed state.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    reload_start = time.perf_counter()
    model = load_model()
    report['reload_seconds'] = time.perf_counter() - reload_start
    report['startup_seconds'] = time.perf_counter() - start
    return model, report
