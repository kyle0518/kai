"""Shape-based VRAM peaks for KAI's checkpointed full CUDA trainer.

Kept separate from the static placement in full.plan: estimate exactly the cut
the trainer will use, not a hypothetical cut the emitted command can't request.
All coefficients below are budgeting allowances, not measured CUDA allocations.
"""
from dataclasses import dataclass
from math import prod

from kai_model.mtp_config import LOGIT_CHUNK

GIB = 2**30


@dataclass(frozen=True)
class Shape:
    hidden: int
    intermediate: int
    vocab: int
    attention_heads: int
    attention_head_dim: int
    delta_heads: int
    delta_key_dim: int
    delta_value_dim: int
    head_elements: int
    shared_elements: int
    layer_elements: tuple
    layer_types: tuple
    checkpoint_groups: tuple
    dual_cores: tuple = ()
    gated_residual: bool = False
    ple_layers: tuple = ()

    @classmethod
    def from_model(cls, model, config):
        decoder = model.model
        layers = tuple(tuple(layer.parameters()) for layer in decoder.layers)
        elements = tuple(sum(p.numel() for p in params) for params in layers)
        groups = tuple((i,) for i in range(len(layers)))
        dual = tuple(getattr(decoder, 'cores', ()))
        if dual:
            # Full stock decoder layer checkpoints are reused per visit.
            gates = tuple(sum(p.numel() for p in g.parameters()) for g in decoder.loop_gates)
            elements = tuple(n + sum(g for c, g in zip(dual, gates, strict=True) if c[-1] == i)
                             for i, n in enumerate(elements))
            groups = tuple((i,) for i in decoder.schedule)
        memory = getattr(decoder, 'kai_ple', None)
        ple_layers = tuple(memory.settings['layers']) if memory is not None else ()
        if memory is not None:
            elements = tuple(n + (sum(p.numel() for p in memory.readers[str(i)].parameters())
                                  if i in ple_layers else 0) for i, n in enumerate(elements))
        intermediate = (config.moe_intermediate_size * config.num_experts_per_tok
                        + config.shared_expert_intermediate_size
                        if getattr(config, 'model_type', None) == 'qwen3_5_moe_text' else config.intermediate_size)
        return cls(config.hidden_size, intermediate, config.vocab_size,
                   config.num_attention_heads, config.head_dim, config.linear_num_value_heads,
                   config.linear_key_head_dim, config.linear_value_head_dim,
                   model.lm_head.weight.numel(), sum(p.numel() for p in model.parameters()) - sum(elements),
                   elements, tuple(config.layer_types), groups, dual,
                   bool(getattr(model, '_kai_architecture', {}).get('gated_residual')), ple_layers)


def fsdp_state(shapes, count, optimizer='adamw', *, muon_masks=None, optimizer_methods=None,
               muon_compute_dtype='bf16'):
    # DTensor shards dimension 0; use the largest (possibly rounded-up) shard.
    static, update = 0, 0
    for index, shape in enumerate(shapes):
        kind = optimizer_methods[index] if optimizer_methods is not None else optimizer
        local_shape = ((shape[0] + count - 1) // count, *shape[1:]) if shape else ()
        local = prod(local_shape)
        if kind == 'adafactor':
            if len(shape) == 2:
                # Row factor is sharded, column factor is replicated.
                moments = local_shape[0] + shape[1]
                workspace = 4 * local + 12 * (shape[1] + 2)
            elif len(shape) > 2:
                moments = local // shape[-1] + local // shape[-2]
                workspace = 4 * (local + moments)
            else:
                moments, workspace = local, 8 * local
            static += 8 * local + 4 * moments
            update = max(update, workspace)
        elif kind == 'lion':
            from .lion import scratch_bytes

            static += 12 * local
            update = max(update, scratch_bytes(local_shape))
        elif kind == 'muon' and (muon_masks[index] if muon_masks is not None else len(shape) == 2):
            static += 12 * local
            # Full FP32 gathered direction plus Newton-Schulz matrices and Gram products.
            matrix, gram = (24, 16) if muon_compute_dtype == 'fp32' else (16, 8)
            update = max(update, 4 * local + matrix * prod(shape) + gram * min(shape) ** 2)
        else:
            static += 16 * local
            update = max(update, 8 * local)
    return static, update


@dataclass(frozen=True)
class Peak:
    floor: int
    backward: int
    margin: int

    @property
    def estimated(self):
        return max(self.floor, self.backward)

    @property
    def required(self):
        return self.estimated + self.margin


def estimate(shape, states, *, mode, cut, batch_size, max_length, mixed_precision, mp_pipeline=False, mtp_depth=0):
    """One allowance per position in the trainer's placement, in CUDA bytes."""
    # Bound both the padded input length and supervised positions by max_length.
    # CPT usually scores almost every token. SFT only gathers targets, but without
    # reading the prepared data it is unsafe to assume targets are short.
    n = batch_size * max_length
    tokens_squared = n * max_length
    hidden = n * shape.hidden
    # Both AMP modes use 2-byte compute casts. TF32 is an FP32 operation
    # policy, not a smaller storage dtype, so it does not change this budget.
    precision = 4 if mixed_precision == 'off' else 2
    # AMP logits/backward cast and concurrent FP32 log-softmax / CE backward
    # buffers. This is concentrated on cuda:0 in a layer split (tied LM head).
    logit_rows = min(n, LOGIT_CHUNK) if mtp_depth else n
    ce = (3 * 4 + precision) * logit_rows * shape.vocab
    # Allow the tied weight's autocast copy and the low-precision GEMM
    # gradient as the loss is backpropagated through the projection.
    head_backward = ce + (2 * precision * shape.head_elements if precision < 4 and mode != 'fsdp2' else 0)

    # A saved residual/checkpoint boundary and retained outputs, in FP32.
    boundary = 2 * 4 * hidden
    # Budget for the math SDPA fallback (padded masks or different CUDA kernels),
    # and the non-fused PyTorch Gated DeltaNet with 64-token chunks, even if a
    # machine's optional fused kernels would reduce memory.
    mha = 3 * 4 * tokens_squared * shape.attention_heads
    chunks = (max_length + 63) // 64
    dk, dv = shape.delta_key_dim, shape.delta_value_dim
    delta = (4 * batch_size * chunks * shape.delta_heads
             * (dk * dv + 8 * 64**2 + 4 * 64 * (3 * dk + dv)))
    # Retained activation/casts inside one rematerialized decoder block: norms,
    # projections, FFN gate/up/product, attention and their backward workspaces.
    base_layer = 4 * n * (6 * shape.hidden + 4 * shape.intermediate)
    if shape.gated_residual:
        # Two sublayer writebacks; checkpointing replays only one physical
        # layer at a time. Budget FP32 casts, scores, scales and backward saves.
        base_layer += 12 * 4 * hidden
    layer_work = tuple(base_layer + (
        mha + 6 * precision * n * shape.attention_heads * shape.attention_head_dim
        if kind == 'full_attention' else delta
    ) + (precision * params if precision < 4 and mode != 'fsdp2' else 0)
                       for kind, params in zip(shape.layer_types, shape.layer_elements, strict=True))

    peaks = []
    for part, (static, largest_update) in enumerate(states):
        start, end = ((0, cut) if part == 0 else (cut, len(layer_work))) if mode == 'split' else (0, len(layer_work))
        groups = tuple(g for g in shape.checkpoint_groups if start <= g[0] < end)
        stash = boundary * len(groups) + 4 * tokens_squared  # causal mask
        # FP32 delta, RMS, tanh and their backward saves at each local gate.
        stash += 6 * 4 * hidden * sum(start <= g[-1] < end for g in shape.dual_cores)
        if shape.ple_layers:
            # Exact index buffers, shared lookup gradients, and retained read-out activations.
            from kai_model.ple_config import ROWS, WIDTH

            if mode != 'split' or part == 0:
                stash += 2 * ROWS * 8 + 4 * n * (2 * WIDTH + 8)
            stash += 4 * n * (shape.hidden + 8 * WIDTH) * sum(start <= i < end for i in shape.ple_layers)
        work = max((layer_work[g[0]] for g in groups), default=0)
        if mode != 'split' or part == 0:
            work = max(work, head_backward)
            if mtp_depth:
                # MTP keeps a hidden boundary per hop but recomputes one
                # full-attention draft block and one vocabulary chunk at a time.
                stash += (mtp_depth + 1) * boundary
                work = max(work, base_layer + mha + head_backward)
        backward = static + stash + work
        if mode == 'split' and mp_pipeline:
            # One lookahead decoder retains another set of checkpoint boundaries.
            # Its forward may overlap one rematerialized layer or the single LM
            # head, but there is never a second live vocabulary-sized CE graph.
            backward += stash + max(layer_work[start:end], default=0) + GIB // 4
        comms = 0
        if mode == 'ddp':
            # Before gradient_as_bucket_view aliases are established, a gradient
            # and its all-reduce bucket can both be live. Reserve NCCL workspace.
            backward += 4 * (shape.shared_elements + sum(shape.layer_elements))
            comms = GIB // 4
        if mode == 'fsdp2':
            # Root contains the tied embedding/head and shared parameters. A decoder
            # unit can be gathered/prefetched while root owns its full weights.
            # Include gather/grad buffers beyond the persistent local shards.
            backward += (precision + 4) * shape.shared_elements + 2 * precision * max(shape.layer_elements)
            comms = GIB // 2
        peak = max(static + largest_update, backward)
        # Keep room for CUDA context, libraries, allocation granularity and
        # fragmentation; not a replacement for a dry run on the real GPU.
        margin = max(5 * GIB // 4, (peak + 7) // 8) + comms
        peaks.append(Peak(static + largest_update, backward, margin))
    return tuple(peaks)
