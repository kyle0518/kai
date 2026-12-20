# 2B architecture guide

[Home](../README.md) · **English** · [繁體中文](architecture-lab.zh-TW.md) · [LoopRes training](training-stages.md#loop)

**[DualLoop: current default planner architecture](dual-loop.md)**


### Goals and acceptance criteria

LoopRes is Lai’s Loop Transformer architecture. Select it in the first stage with `--architecture loopres` and inherit it in SFT using `--init-full`. This path supports full-weight CPT/SFT and unquantized evaluation. Handoff, reloading and generation have been checked using a small CPU model; quality of the full Qwen3.5-2B run remains unverified. MoE is a separate Top-1 rsLoRA SFT experiment.

| Observation | Next step | When to stop |
|---|---|---|
| The right evidence is already in the history, but the model fails at cross-turn corrections or multi-condition tasks. | Compare the fixed **LoopRes** architecture. | If supplying correct context fixes the failure, improve retrieval or data first. |
| The same base improves on each task family separately, but one mixed run hurts both. | Test request-level **LoRA experts** before adding FFN MoE. | If even oracle task labels fail to beat one mixed LoRA, do not add a router. |

<a id="dense"></a>
### Dense baseline (optional)

Use this only if you need a non-recurrent baseline, with the same prepared corpus and pinned Qwen3.5-2B instruction model as the LoopRes quick start.

```bash
./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture dense --data data/cpt --output runs/cpt-dense --epochs 1
```

### Run one update per configuration

First prepare the Stage 02 data so `data/sft-v2/` contains `train.jsonl`, `validation.jsonl` and `manifest.json`. These are independent CUDA runs; there is no need to train them in parallel.

```bash
data=data/sft-v2
common=(--train "$data/train.jsonl" --validation "$data/validation.jsonl"
        --device cuda --max-steps 1 --max-length 512 --gradient-accumulation 1 --seed 42)
base=(--model Qwen/Qwen3.5-2B)
python3 -m training.train "${common[@]}" "${base[@]}" --architecture dense --output runs/arch-dense-smoke
python3 -m training.train "${common[@]}" "${base[@]}" --architecture loopres --output runs/arch-loopres-smoke
python3 -m training.train "${common[@]}" --model Qwen/Qwen3.5-2B --method rslora --architecture moe \
  --architecture-layers 11 --moe-experts 2 --output runs/arch-moe-smoke
```

Each run should report finite loss, supervised tokens and a reloadable `checkpoint.pt`. Keep the entire run directory. Full models track architecture and integrity in `run.json` and `summary.json`. MoE additionally reads `adapter/lai_architecture.json`. Resume with the same architecture, settings and code revision.

```bash
python3 -m evaluation.sft --device cuda --full-run runs/arch-loopres-smoke --output runs/arch-loopres-eval
python3 -m evaluation.sft --device cuda --adapter runs/arch-moe-smoke/adapter --output runs/arch-moe-eval
```

Paired LoopRes evaluation reloads the full checkpoint and uses the same examples as the base model. Both use generation caches by default. This is not a deployment-speed test. See the [Kaggle quick reference](kaggle-quick-reference.md#loop).

### Shared starting point, data and controls

1. Pin the model revision, tokenizer, chat template, manifest and evaluation version. If starting with CPT, select LoopRes there; you cannot cross architectures when transferring weights.
2. Keep two training groups: **verifiable state updates and multi-condition tasks**, and **natural dialogue and general requests**. For the first group, retain `family_id`, `messages`, event order and ground truth that can be recomputed. Include matched one-step and multi-step cases. For the second group, use human-reviewed Traditional Chinese demonstrations. The current MoE prototype uses reviewed SFT data and does not require `task_type`. If supervised routing is added later, retain the task label separately rather than including it in the user prompt. Keep ordinary dialogue replay in both groups, and isolate Stage 00/04 items, their variants and held-out answers.
3. Test equivalence, gradients and saving on a **small PyTorch CPU setup**, then run a **single GPU update** on the full 2B model. Change one thing at a time. Compare at equal data and supervised tokens, and separately at equal training GPU time. Compare inference at equal measured latency or compute. Evaluate regressions item by item rather than crediting extra compute as an architecture gain.

<a id="loopres-design"></a>
### 05A LoopRes: cross-round attention residuals

**Why 6/12/6?** [Table 7](https://arxiv.org/html/2611.31094v3#A1) uses the first and last quarters of the 24-layer Qwen3.5-2B-Base backbone once and repeats the middle half three times. With zero-based indices: prelude 0–5, core 6–17 and coda 18–23. The core's two six-layer blocks, A (6–11) and B (12–17), define residual sources, not Qwen's four-layer attention pattern of three Gated DeltaNet layers and one full-attention layer. A span of 12 preserves that pattern across passes. There are 24 physical layers and 48 layer passes.

**How do the residual connections work?** Each sublayer reads a learned mixture of the prelude, A/B from the prior pass, completed blocks from the current pass and the current block's partial sum. For example, block B in pass 2 reads the prelude, A/B from pass 1 and A from pass 2. Its own partial sum becomes available after that block's first attention sublayer. Pass 3 has no direct connection to pass 1 (`W=1`). The final readout combines the prelude and both blocks from passes 2 and 3 before the coda; it is not a fourth pass. See [LoopRes §2.4](https://arxiv.org/html/2611.31094v3#S2.SS4).

Training still uses `use_cache=False`. For unquantized generation, the 48 logical visits each keep their own history: 12 KV caches and 36 convolution/recurrent states. Only unprocessed tokens go through the 48 visits after prefill; depth-residual reads are local to each token. CPU/CUDA full CPT/SFT are supported, including CUDA layer splitting outside the recurrent core. [Recurrent MTP](mtp.md) is optional in CPT/SFT. TPU, RL and quantized export are not supported. Measure quality on unseen Traditional Chinese, multi-condition reasoning and cross-turn corrections.

### 05B MoE: validate task specialization before replacing FFNs

**What to establish:** multiple experts need to preserve quality on both task families at a reasonable cost. A higher parameter count alone is not evidence.

1. **E1: add the low-cost LoRA expert control.** Compare mixed rank 16, two task-specific rank-8 adapters (approximately the same total trainable parameter count), and mixed rank 8 (matching active parameters). First use known task labels to choose an adapter as an oracle diagnostic. Then try a request-level router that only sees the prompt; deployment does not include task labels. Evaluate single-family, mixed and unseen types, and measure routing mistakes and fallback to the mixed model. Stop if the oracle does not win.
2. **E2: test small dense-to-sparse upcycling.** Start with one replaced FFN, such as layer 11. Expand to layers 8–11 only after equivalence and single-update checks pass. Copy each original SwiGLU FFN into two experts and add a Top-1 router; attention and DeltaNet stay unchanged. Verify logits with exact expert copies and selected-expert output scale 1. For `d=2048`, `ffn=6144` and three projections, one layer adds roughly 37.75M FFN parameters and four add 150.99M (approximately 288 MiB in BF16 for those weights alone, excluding router, gradients, optimizer state or buffers). Computing one expert per token does not mean loading just one expert. Top-2 over two experts computes both and is not this sparse test.
3. **Give the router a training signal.** Identical experts do not specialize on their own. The implementation trains `lai_router` and applies LoRA to each expert’s `gate_proj`, `up_proj` and `down_proj`. Two experts over four layers at rank 16 add roughly 3.15M trainable expert parameters, excluding the router. A straight-through selected probability supplies gradients while the forward weight remains 1. The load-balancing term has weight 0.01 on valid tokens. Hard argmax itself is not differentiable. The first version drops no tokens and logs expert loads. Task-label warmup, fixed capacity and overflow handling are future work. See [Sparse Upcycling](https://arxiv.org/abs/2212.05055).
4. **Acceptance checks.** Record expert load fractions, router entropy, per-group accuracy, peak GPU memory and effective tokens/s. Do not expand to four experts if routing collapses to one, the combined result fails to beat E1, or dispatch exceeds the latency budget. Consider dynamic routing and shape/compilation constraints on TPU only after GPU checks pass; existing TPU SFT support does not imply MoE support.

### Delivery and deployment criteria

- Start with separate A0, Loop-only and MoE-only runs. Try Loop+MoE only if both changes are reproducible and hold up under Stage 04 evaluation, and compare the combination with the stronger individual result. Keep the original checkpoint provenance, execution order or router settings, tests, data and measured costs.
- LoopRes does not currently support RL or quantized export. Verify the quality, saving and loading of unquantized weights before tackling quantized deployment.
