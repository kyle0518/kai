"""Shape-based VRAM peaks for KAI's checkpointed full CUDA trainer.

Kept separate from the static placement in full.plan: estimate exactly the cut
the trainer will use, not a hypothetical cut the emitted command can't request.
All coefficients below are budgeting allowances, not measured CUDA allocations.
"""
from collections import Counter
from dataclasses import dataclass
from math import prod

from kai_model.mtp_config import LOGIT_CHUNK
from kai_model.loss_config import LIGER_TILE_TARGET, liger_tile_rows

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
    esc: bool = False
    loop_lora_layers: tuple = ()
    loop_lora_rank: int = 0
    loop_lora_parameters: int = 0
    loop_lora_workspace: int = 0
    block_attnres: bool = False
    loop_rmsnorm_parameters: int = 0
    s0_layers: tuple = ()
    lastkv_chunk_size: int | None = None
    kv_heads: int = 0
    conv_kernel: int = 4
    delta_key_heads: int = 0
    tied_head: bool = False
    mtp_elements: int = 0
    # Serial MP colocates Loop gates and PLE readers with their decoder layer.
    # FSDP wraps physical layers only; auxiliary modules belong to its root.
    fsdp_root_elements: int | None = None
    fsdp_layer_elements: tuple = ()

    @property
    def fsdp_ownership(self):
        return (self.shared_elements if self.fsdp_root_elements is None else self.fsdp_root_elements,
                self.fsdp_layer_elements or self.layer_elements)

    @classmethod
    def from_model(cls, model, config):
        decoder = model.model
        layers = tuple(tuple(layer.parameters()) for layer in decoder.layers)
        elements = physical = tuple(sum(p.numel() for p in params) for params in layers)
        fsdp_root = sum(p.numel() for p in model.parameters()) - sum(physical)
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
        lora_params = norm_params = workspace = 0
        for i in getattr(decoder, 'loop_lora_layers', ()):
            norm_params += sum(m.kai_second_norm.weight.numel() for m in decoder.layers[i].modules()
                               if hasattr(m, 'kai_second_norm'))
            projections = [m for m in decoder.layers[i].modules() if hasattr(m, 'kai_lora_a')]
            lora_params += sum(m.kai_lora_a.weight.numel() + m.kai_lora_b.weight.numel() for m in projections)
            workspace = max(workspace, sum(2 * m.out_features + decoder.loop_lora_rank for m in projections))
        return cls(config.hidden_size, intermediate, config.vocab_size,
                   config.num_attention_heads, config.head_dim, config.linear_num_value_heads,
                   config.linear_key_head_dim, config.linear_value_head_dim,
                   model.lm_head.weight.numel(), sum(p.numel() for p in model.parameters()) - sum(elements),
                   elements, tuple(config.layer_types), groups, dual,
                   bool(getattr(model, '_kai_architecture', {}).get('gated_residual')), ple_layers,
                   hasattr(decoder, 'kai_esc'), getattr(decoder, 'loop_lora_layers', ()),
                   getattr(decoder, 'loop_lora_rank', 0), lora_params, workspace,
                   hasattr(decoder, 'kai_block_attnres'), norm_params,
                   tuple(i for i, layer in enumerate(decoder.layers)
                         if hasattr(getattr(layer, 'linear_attn', None), 'kai_s0')),
                   getattr(decoder, 'kai_lastkv_chunk_size', None),
                   getattr(config, 'num_key_value_heads', 0), getattr(config, 'linear_conv_kernel_dim', 4),
                   getattr(config, 'linear_num_key_heads', 0),
                   model.lm_head.weight is decoder.embed_tokens.weight,
                   sum(p.numel() for p in model.mtp.parameters()) if getattr(model, 'mtp', None) is not None else 0,
                   fsdp_root, physical)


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


def add_workspace(peaks, extra):
    return tuple(Peak(p.floor, p.backward + extra, p.margin + (extra + 7) // 8) for p in peaks)


def fsdp_peaks(peaks, policy, parameters, mixed_precision):
    """Conservatively add all retained decoder weights and FP32 gradients."""
    from .fsdp2 import delay_sync, keep_weights

    per_weight = (4 if mixed_precision == 'off' else 2) if keep_weights(policy) else 0
    extra = parameters * (per_weight + (4 if delay_sync(policy) else 0))
    return add_workspace(peaks, extra)


def stage_estimator(shape, *, mode, batch_size, max_length, mixed_precision, mp_pipeline=False,
                    mtp_depth=0, linear_ce=None, tiled_fused=False, padded_rows=None, pipeline_window=2,
                    activation_checkpointing='full', activation_offload_mib=0, context_size=1, flash=False,
                    attention_max_length=None, gradient_accumulation=1):
    """One allowance per position in the trainer's placement, in CUDA bytes."""
    from .activations import split_policy
    activation_checkpointing, activation_offload = split_policy(activation_checkpointing)
    # Bound both the padded input length and supervised positions by max_length.
    # CPT usually scores almost every token. SFT only gathers targets, but without
    # reading the prepared data it is unsafe to assume targets are short.
    if context_size > 1:
        # The input is shifted once before right-padding to equal sequence shards.
        max_length = (max_length - 1 + context_size - 1) // context_size
    n = batch_size * max_length
    # For packed segments, sum(T_i²) <= sum(T_i) * max(T_i).
    # Keep full physical token count for all projection, GDN and MLP work.
    attention_width = min(max_length, attention_max_length or max_length)
    tokens_squared = n * attention_width
    hidden = n * shape.hidden
    # Both AMP modes use 2-byte compute casts. TF32 is an FP32 operation
    # policy, not a smaller storage dtype, so it does not change this budget.
    precision = 4 if mixed_precision == 'off' else 2
    # AMP logits/backward cast and concurrent FP32 log-softmax / CE backward
    # buffers. This is concentrated on cuda:0 in a layer split (tied LM head).
    deferred_fused = bool(linear_ce and linear_ce['backend'] == 'fused'
                          and linear_ce.get('liger_mode') == 'deferred')
    fused_tokens = n * (1 + mtp_depth) if deferred_fused else n
    if linear_ce is None:  # Legacy MTP bounded training logits only.
        logit_rows = min(n, LOGIT_CHUNK) if mtp_depth else n
    elif linear_ce['backend'] in ('chunked', 'streamed', 'fused-hybrid'):
        logit_rows = min(n, linear_ce['chunk_size'])
    elif linear_ce['backend'] == 'standard':
        logit_rows = n * (1 + mtp_depth)
    elif linear_ce['backend'] == 'fused' and tiled_fused:
        # For timed CPT only. Allow the same per-row scratch as PyTorch
        # even though Liger can overwrite the logits with their gradients.
        logit_rows = liger_tile_rows(fused_tokens, shape.hidden, shape.vocab, linear_ce)
        if linear_ce.get('chunk_mem_const') == 'auto':
            # Actual supervised row counts can be smaller and choose a
            # different constant. Budget the whole <=128-row envelope.
            logit_rows = max(logit_rows, min(fused_tokens, LIGER_TILE_TARGET))
    elif linear_ce['backend'] == 'cut' and tiled_fused:
        # The projection and LSE reduction are tiled on chip.
        logit_rows = 0
    else:
        # Estimates without a training trial retain the full projection.
        logit_rows = fused_tokens if deferred_fused else n
    ce = (3 * 4 + precision) * logit_rows * shape.vocab
    # Allow the tied weight's autocast copy and the low-precision GEMM
    # gradient as the loss is backpropagated through the projection.
    head_backward = ce + (2 * precision * shape.head_elements if precision < 4 and mode != 'fsdp2' else 0)
    if linear_ce and linear_ce['backend'] in ('streamed', 'fused-hybrid'):
        # Saved dW survives forward; scalar backward creates another dW.
        # These phases do not also require the logit tile. MTP shared-v1
        # accumulates all objectives into one dW; legacy saves one per head.
        weight_grad = 4 * shape.head_elements
        retained = weight_grad * (1 if linear_ce['backend'] == 'fused-hybrid' or linear_ce.get('shared_mtp') == 'v1'
                                  else 1 + mtp_depth)
        cast = 2 * precision * shape.head_elements if precision < 4 else 0
        product = precision * shape.head_elements if precision < 4 else 0
        workspace = max(8 * logit_rows * shape.vocab + product, weight_grad + 4 * hidden * (1 + mtp_depth))
        head_backward = cast + retained + (1 + mtp_depth) * 4 * hidden + workspace
    elif linear_ce and linear_ce['backend'] == 'cut':
        # FP32 gradient accumulators, low precision operands, LSE and targets.
        head_backward += 4 * (shape.head_elements + hidden + 8 * n)
        if mode == 'fsdp2':
            head_backward += precision * shape.head_elements
    elif linear_ce and linear_ce['backend'] == 'fused':
        # Liger forward mode saves one weight-gradient per objective.
        # Deferred mode combines all per-token gradients in backward and
        # retains no full dW in forward; budget the one backward accumulator.
        head_backward += (1 if deferred_fused else 1 + mtp_depth) * 4 * shape.head_elements
        # In addition to the FP32 accumulators, allow a temporary weight
        # product (mm + cast on older kernels), one input gradient and
        # per-row loss per objective. The GEMM scratch is reused.
        head_backward += 4 * shape.head_elements + (1 + mtp_depth) * 4 * (hidden + n)
        if precision < 4 and mode == 'fsdp2':
            head_backward += precision * shape.head_elements
    elif linear_ce and linear_ce['backend'] == 'chunked' and (n > logit_rows or mtp_depth):
        # A chunk's weight gradient may coexist with the partially accumulated gradient.
        head_backward += 4 * shape.head_elements

    # A saved residual/checkpoint boundary and retained outputs, in FP32.
    boundary = 2 * 4 * hidden
    # Budget for the math SDPA fallback (padded masks or different CUDA kernels),
    # and the non-fused PyTorch Gated DeltaNet with 64-token chunks, even if a
    # machine's optional fused kernels would reduce memory.
    rows = padded_rows or batch_size
    dk, dv = shape.delta_key_dim, shape.delta_value_dim
    size = shape.lastkv_chunk_size or max_length
    width = min(size, max_length)
    seams = (max_length - 1) // size
    rectangle = n * min(width, attention_width)
    base_per_token = 4 * (6 * shape.hidden + 4 * shape.intermediate)
    if shape.gated_residual:
        base_per_token += 12 * 4 * shape.hidden
    delta_per_tile = 4 * shape.delta_heads * (dk * dv + 8 * 64**2 + 4 * 64 * (3 * dk + dv))
    # CP exchanges local T, all heads for global T, local heads. Math
    # attention thus requires T_global² / world scores, not T_local².
    score_bytes = 0 if flash else 3 * 4 * shape.attention_heads * context_size
    qkv_bytes = precision * shape.attention_heads * shape.attention_head_dim
    exchange = 0
    if context_size > 1:
        # Bound simultaneously live send, receive, transpose and autograd
        # buffers. Include KV replication up to the number of query heads.
        packet = max(3 * shape.attention_heads * shape.attention_head_dim,
                     2 * (shape.delta_key_heads or shape.delta_heads) * dk + shape.delta_heads * (dv + 2))
        exchange = 4 * 4 * packet * n

    def workspace(tokens, area, tiles, kv_tokens):
        # A replay sees only one chunk of queries, but potentially the entire
        # prefix of K/V. Account for GQA expansion on the math SDPA path.
        attn = score_bytes * area + qkv_bytes * (4 * tokens + 2 * kv_tokens)
        if flash:
            attn += 4 * tokens * shape.attention_heads * 4  # per-row LSE and reductions
        return tuple(base_per_token * tokens + exchange + (attn if kind == 'full_attention' else tiles * delta_per_tile)
                     + (precision * params if precision < 4 and mode != 'fsdp2' else 0)
                     for kind, params in zip(shape.layer_types, shape.layer_elements, strict=True))

    active = batch_size * width
    # In single-accelerator LastKV, an exact equal-length packed group can
    # execute as independent batched rows rather than serial sample chunks.
    # Bound the concurrent scratch by both total tokens and the row envelope.
    # This also safely covers the planner's padded-token row envelope.
    if shape.lastkv_chunk_size and mode == 'single' and padded_rows:
        active = min(n, max(batch_size, padded_rows) * width)
    layer_work = workspace(active, rectangle, (active + 63 * rows) // 64, n)
    retained = layer_work
    if seams and activation_checkpointing in ('alternate', 'off', 'mlp'):
        # Uncheckpointed layers retain every chunk's concatenated prefix.
        # Sum C + 2C + ... + (chunks - 1)C + T, including a partial tail.
        kv_tokens = n + batch_size * size * seams * (seams + 1) // 2
        tiles = (n + 63 * (rows + batch_size * seams)) // 64
        retained = workspace(n, tokens_squared, tiles, kv_tokens)
    if activation_checkpointing == 'mlp':
        # Keep every mixer save and all AMP weight casts. Only the MLP's
        # gate, SiLU, up projection and product are inside the checkpoint.
        retained = tuple(size - 4 * 4 * n * shape.intermediate for size in retained)
    elif activation_checkpointing == 'mixer':
        # Both norms, both residuals and the MLP remain live for all tokens.
        # LastKV constructs each local attention mask outside the mixer. Allow
        # for the materialized, padded fallback across every chunk and visit.
        retained = tuple(base_per_token * n
                         + (precision * params if precision < 4 and mode != 'fsdp2' else 0)
                         + (4 * tokens_squared if shape.lastkv_chunk_size and kind == 'full_attention' else 0)
                         for kind, params in zip(shape.layer_types, shape.layer_elements, strict=True))

    def stage(part, start, end, state):
        static, largest_update = state
        groups = tuple(g for g in shape.checkpoint_groups if start <= g[0] < end)
        mask = 0 if flash else 4 * rectangle * context_size ** 2
        stash = boundary * len(groups) + mask
        backward_overlap = head_overlap = 0
        if seams:
            # Differentiable state at every seam. Never divide all training
            # activations by layer count as one might for a decoding KV cache.
            full = sum(shape.layer_types[g[0]] == 'full_attention' for g in groups)
            archived = full + int(full > 0 and end < len(shape.layer_types))
            kv_history = 2 * 4 * n * shape.kv_heads * shape.attention_head_dim * archived
            channels = 2 * (shape.delta_key_heads or shape.delta_heads) * dk + shape.delta_heads * dv
            state = shape.delta_heads * dk * dv + (shape.conv_kernel - 1) * channels
            recurrent_history = 4 * batch_size * seams * state * (len(groups) - full)
            stash += kv_history + recurrent_history
            # Backward traverses the recurrent and archived-KV branches as
            # well as the hidden stream. Their pending gradients may coexist
            # with still-live forward histories, including Loop's second visit.
            backward_overlap += kv_history + recurrent_history
            if part == 0:
                stash += 4 * hidden  # concatenated decoder output
        # FSDP2's unsharded gathers, local shards and delayed-sync gradient
        # buffers have separate allowances below/in fsdp_peaks. Do not charge
        # a second full unsharded replica for its local grad.
        if gradient_accumulation > 1 and mode != 'fsdp2':
            # The previous microbatch already populated .grad. Autograd can
            # hold a second gradient for a shared physical parameter until
            # all of its uses in the current graph have contributed.
            visits = Counter(g[0] for g in groups)
            repeated = sum(shape.layer_elements[i] for i, count in visits.items()
                           if seams or count > 1)
            owns_shared = mode != 'split' or part == 0
            shared = 0
            if owns_shared:
                if seams:
                    shared = shape.shared_elements
                    if shape.ple_layers:
                        from kai_model.ple_config import ROWS, WIDTH

                        # Both tables are looked up once before the chunk loop.
                        # Their dense gradient is computed after the readers'
                        # input partials have joined, not pending throughout replay.
                        shared = max(0, shared - 2 * ROWS * WIDTH)
                    head_overlap = 4 * shared
                else:
                    # Even with no LastKV seam, the tied vocabulary gradient
                    # can wait for the input embedding's backward, and MTP's
                    # one physical draft predictor is reused across horizons.
                    shared = shape.head_elements if shape.tied_head else 0
                    head_overlap = 4 * shape.mtp_elements if mtp_depth > 1 else 0
                    # Chunked/fused/streamed CE already allows a pending dW or
                    # a separate full weight-gradient accumulator at the head;
                    # its persistent tied contribution still overlaps trunk replay.
            # Count physical weights once, not the number of logical visits.
            # A Loop with a single chunk (or no LastKV) still has repeated cores.
            backward_overlap += 4 * (repeated + shared)
        if activation_checkpointing in ('alternate', 'off'):
            # Live non-checkpointed layers keep their forward saves across the decoder.
            stash += sum(retained[g[0]] for g in groups if activation_checkpointing == 'off' or g[0] % 2)
        elif activation_checkpointing in ('mixer', 'mlp'):
            stash += sum(retained[g[0]] for g in groups)
            # Reserve the full adapter allowance for a second visit even
            # though some of its projections are inside the checkpoint.
            stash += 4 * n * shape.loop_lora_workspace * sum(
                start <= i < end for i in shape.loop_lora_layers)
        if activation_offload and mode not in ('split', 'fsdp2', 'cp', 'cp-fsdp2') and not mp_pipeline and hidden:
            # Only saved activations are candidates; parameters/state, local
            # recompute workspace, live histories and CE are not credited.
            # The retained-workspace allowance is a ceiling: a real worker
            # must still pass because views/aliases may stay resident.
            limit = activation_offload_mib << 20
            slots = limit // (4 * hidden)
            boundary_credit = precision * hidden * min(max(0, len(groups) - 2), slots)
            additional = 0
            if activation_checkpointing in ('alternate', 'off'):
                additional = sum(retained[g[0]] for g in groups
                                 if activation_checkpointing == 'off' or g[0] % 2)
            elif activation_checkpointing in ('mixer', 'mlp'):
                additional = sum(retained[g[0]] for g in groups)
            stash -= min(limit, boundary_credit + additional)
        # FP32 delta, RMS, tanh and their backward saves at each local gate.
        stash += 6 * 4 * hidden * sum(start <= g[-1] < end for g in shape.dual_cores)
        block_work = 0
        if shape.block_attnres:
            # FP32 block deltas plus one checkpointed depth read and its backward work.
            sources = len(shape.layer_types) // 4
            stash += 4 * hidden * (sources + 2)
            block_work = 4 * hidden * (5 * sources + 2)
        if shape.esc:
            # FP32 normalized embedding, its backward path and writeback workspace.
            stash += 4 * 4 * hidden
        if shape.ple_layers:
            # Exact index buffers, shared lookup gradients, and retained read-out activations.
            from kai_model.ple_config import ROWS, WIDTH

            if mode != 'split' or part == 0:
                stash += 2 * ROWS * 8 + 4 * n * (2 * WIDTH + 8)
            stash += 4 * n * (shape.hidden + 8 * WIDTH) * sum(start <= i < end for i in shape.ple_layers)
        work = max((layer_work[g[0]] for g in groups), default=0)
        if any(start <= i < end for i in shape.loop_lora_layers):
            # A checkpoint replays a single visit at a time.
            work += 4 * n * shape.loop_lora_workspace
        if any(start <= i < end for i in shape.s0_layers):
            # Initial states and gradients for a rematerialized batch. Model
            # weights and optimizer state are already counted per physical layer.
            work += 2 * 4 * rows * shape.delta_heads * dk * dv
        work = max(work, block_work) + backward_overlap
        if shape.ple_layers and (mode != 'split' or part == 0):
            from kai_model.ple_config import ROWS, WIDTH

            # Dense PLE table gradients may join a prior microbatch's
            # .grad at the end of backward.
            work = max(work, 2 * 4 * ROWS * WIDTH)
        if mode != 'split' or part == 0:
            work = max(work, head_backward + head_overlap)
            if mtp_depth:
                # MTP keeps a hidden boundary per hop but recomputes one
                # full-attention draft block and one vocabulary chunk at a time.
                stash += (mtp_depth + 1) * boundary
                compact = 0
                if padded_rows and padded_rows > 1:
                    # Packed MTP batches valid anchors' FC/norms/QKV/MLP
                    # while keeping the attention segments independent. Allow
                    # compact gather/reassembly and expanded GQA buffers.
                    compact = 8 * 4 * hidden + 6 * qkv_bytes * n
                work = max(work, base_per_token * n + score_bytes * tokens_squared + head_backward
                           + compact + head_overlap)
        # The loss/MTP backward must supply its hidden gradient before
        # decoder replay. Do not add the full decoder gradient input
        # buffers to the peak of the already-consumed loss tile.
        backward = static + stash + work
        if mode == 'split' and mp_pipeline:
            # At most one active decoder kernel per stage for N-way MP.
            # All live flights retain boundaries, but only one head runs CE.
            backward += (pipeline_window - 1) * stash + max(layer_work[start:end], default=0) + GIB // 4
        comms = 0
        if mode in ('ddp', 'cp'):
            # Before gradient_as_bucket_view aliases are established, a gradient
            # and its all-reduce bucket can both be live. Reserve NCCL workspace.
            backward += 4 * (shape.shared_elements + sum(shape.layer_elements))
            comms = GIB // 2 if mode == 'cp' else GIB // 4
        if mode == 'fsdp2':
            # Root contains the tied embedding/head and shared parameters. A decoder
            # unit can be gathered/prefetched while root owns its full weights.
            # Include gather/grad buffers beyond the persistent local shards.
            root, layers = shape.fsdp_ownership
            backward += (precision + 4) * root + 2 * precision * max(layers)
            comms = GIB // 2
        peak = max(static + largest_update, backward)
        # Keep room for CUDA context, libraries, allocation granularity and
        # fragmentation; not a replacement for a dry run on the real GPU.
        margin = max(5 * GIB // 4, (peak + 7) // 8) + comms
        return Peak(static + largest_update, backward, margin)

    return stage


def estimate(shape, states, *, mode, cut, **options):
    from .mp_layout import intervals

    if mode in ('cp', 'cp-fsdp2'):
        options['context_size'] = len(states)
        if mode == 'cp-fsdp2':
            mode = 'fsdp2'
    stage = stage_estimator(shape, mode=mode, **options)
    depth = len(shape.layer_types)
    ranges = (intervals(depth, (cut,) if isinstance(cut, int) else cut)
              if mode == 'split' else ((0, depth),) * len(states))
    return tuple(stage(i, a, b, state) for i, ((a, b), state) in enumerate(zip(ranges, states, strict=True)))
