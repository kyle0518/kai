# Variable-length sequence packing

[Home](../../README.md) · **English** · [繁體中文](variable-length.zh-TW.md)

Without a token budget, direct training uses fixed-size batches. With a budget, the trainer groups complete CPT windows or SFT conversations and keeps samples isolated.

| Setting | Grouping |
| --- | --- |
| `--packing bucket` or a budget alone on a fresh run | Group similar lengths. Rows times the longest decoder length must fit the budget. A row shorter than half the longest starts a new batch. |
| `--packing bfd` | Pack complete sequences with Best-Fit Decreasing and remove padding. |
| `--packing off` with a budget | Retain legacy padded BFD. Padding can expand the physical rectangle beyond the budget. |

Omit batching flags on resume to restore the original ordering. New length buckets record `grouping=length-v1`.

## Choosing a configuration with prepared lengths

```bash
./kai plan cpt --goal throughput --data data/cpt
./kai plan sft --goal throughput --data data/sft --token-budget 4096
./kai verify --focus batching --examples 16 --max-length 128 --token-budget 640
```

With prepared data and unpinned batching settings, throughput planning samples actual length quantiles and retains each example's supervision length. Trials use random weights and token IDs. Plan screens GPU layouts and CE families for memory, times one fitting size per family, then tries alternative batches on up to two shortlisted layouts. Fixed microbatches use one or two examples. Variable lengths also qualify for buckets and BFD with an automatic budget of `max_length - 1`. A supplied token budget limits the search to token batching. Set `--packing` to pin the grouping. Plan never automatically enables packing without prepared data or when benchmarking is disabled.

Trials compare the same rows and supervision. The table shows sequences per microbatch, padding and actual kernels. For otherwise identical setups, Plan favors a measured segmented path within 5% of the fastest throughput. Results depend on the length distribution, hardware and precision. When Plan introduces token batching it estimates accumulation from the sample. Actual examples per update vary. Pin `--global-batch-size` for a fixed example count.

## Usage

```bash
# Plan a packed run. The JSON includes the resolved policy and epoch-0 token metrics.
./kai plan cpt --data data/cpt --packing bfd --token-budget 4096 --json plan.json

# Train with a per-rank, per-microbatch decoder-token budget.
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-packed \
  --packing bfd --token-budget 4096

# Treat 8192 as the budget for one whole optimizer update.
./kai train sft --model Qwen/Qwen3.5-2B --data data/sft --output runs/sft-packed \
  --packing bfd --token-budget 8192 --token-budget-scope global \
  --gradient-accumulation 8 --no-packing-shuffle
```

Both `bucket` and `bfd` require `--token-budget`. The budget counts **decoder-input tokens** (`prompt + target - 1`), not vocabulary-projections or supervised tokens. A global budget is divided by the data-parallel world size and gradient accumulation, with a minimum effective budget of one token. The trainer chooses each microbatch's example count automatically; `--batch-size` is not used to slice token-planned microbatches.

Packing supports one GPU, DDP, FSDP2, and serial model parallelism. It is rejected with `--mp-pipeline`, including automatic planner selection of that layout.

## Shared sample format

`training.variable.VariableLengthExample` is the common CPT/SFT representation:

| Field | Meaning |
| --- | --- |
| `input_ids` | Complete, untruncated `prompt + target` sequence. |
| `labels` | One label per decoder input; position `i` predicts `input_ids[i + 1]`. SFT prompt positions are `-100`. |
| `position_ids` | Zero-based, contiguous positions that restart for every sample. |
| `loss_mask` | Boolean supervision mask aligned with `labels`. |
| `sample_id`, `document_id` | Stable sample and source-document identities. |
| `sample_index`, `document_index`, `source_length` | Ordering and provenance metadata. |

`VariableLengthBatch` flattens complete samples into one physical row and records `cu_seqlens`, `max_seqlen`, per-sample slices, and contiguous same-document runs. The packed collator emits flat `input_ids`/`labels`, reset `position_ids`, and boundaries; padded collation never emits packed-boundary keys.

## Deterministic planning

1. Read only example-length and supervised-length metadata.
2. Apply the chosen grouping policy under the decoder-token budget. An over-budget example becomes a complete singleton bin; it is never truncated.
3. Optionally shuffle examples and finished bins with the run seed. Each epoch uses a new deterministic seed and repacks the split.
4. Group complete microbatches into optimizer updates. DDP/FSDP2 ranks first receive equal microbatch counts, then minimize `physical_tokens + supervised_tokens` (bucket) / `valid_tokens + supervised_tokens` (BFD), with valid/supervised counts as tie-breakers.
5. Materialize only the rows in the current rank's bins.

The policy, seed, effective/requested budgets, source hashes, and packed capability record are saved in the run signature. Resume inherits omitted batching flags and rejects a changed policy. Bad-batch skipping advances the same deterministic data cursor without applying an optimizer update.

For million-sample planning, see [Scalable packing and bounded epoch plans](../development/scalable-packing.md) for the compact CSR plan format, dual-heap BFD index, `EpochPlanCache` integration, compatibility-signature checklist, and CPU benchmark commands.

## Sample isolation

No dense block-diagonal attention mask is constructed.

- **Full attention:** uses the active Transformers FlashAttention variable-length interface on CUDA. Other backends use one causal SDPA call per sample, with work proportional to the sum of sample lengths squared.
- **Gated DeltaNet** uses `--varlen-gdn auto` to probe [native packed GDN](varlen-gdn.md). After successful forward and backward checks each layer runs one `seq_idx` convolution and one FLA `cu_seqlens` call. The segmented fallback resets recurrent state and convolution history per sample. Requesting `native` makes a failed probe fatal.
- **RoPE/PLE:** reset per-sample positions prevent cross-sample rotary and N-gram history.
- **MTP:** targets use physical packed offsets but are masked at sample boundaries. All-short horizons still execute an isolated zero-weight prediction so MTP parameters remain in the distributed computation graph.
- **Projection:** the primary and MTP heads compact ignored positions before vocabulary projection. Answer-only SFT does not pay to project prompt logits.

Hugging Face flattening aliases (`cu_seq_lens_q/k`, `max_length_q/k`, and `seq_idx`) are accepted and validated against the canonical boundaries. Packed metadata is removed before any per-sample stock forward.

## Metrics and acceptance

Token-planned updates add the following to `metrics.jsonl`:

- `valid_tokens`, `supervised_tokens`, `valid_tokens_per_second`, and `supervised_tokens_per_second`;
- `padding_ratio` and `packing_utilization`;
- `rank_valid_tokens`, `rank_supervised_tokens`, `rank_workload`, and their differences/ratio;
- existing `peak_allocated_bytes` / `peak_allocated_per_gpu` measurements.

Gradient normalization always uses the **global supervised-token denominator**. Empty-tail ranks execute a deterministic real fallback microbatch with zero weight, preserving collectives without duplicating data in the denominator. `rank_tokens` remains an alias for `rank_valid_tokens`.

`kai plan` reports epoch-0 token metrics when prepared lengths are available. Its token-batching VRAM estimate uses the actual prepared BFD-bin rectangle when possible, otherwise a worst-case physical-token envelope. `kai bench-train` reports token-only candidate/baseline epoch plans; its timed updates still use matched legacy fixed batches and must not be interpreted as packed-kernel measurements.

CPU regressions cover format validation, BFD completeness, deterministic resume, rank balancing, padded/packed numerical and gradient equivalence, segmented attention, S0, MTP boundaries, and CLI/plan integration. The native packed GDN CPU reference tests and opt-in CUDA acceptance tests are documented in [native variable-length GDN](varlen-gdn.md). On the target GPUs, also compare packed and isolated runs with the same data and seed:

```bash
python -m unittest -v tests.test_variable tests.test_token_batching tests.test_varlen tests.test_varlen_gdn
./kai doctor --packing bfd --token-budget 4096
./kai train cpt --data data/cpt --output runs/cpt-packed \
  --packing bfd --token-budget 4096 --eval-every 0
```

Inspect loss curves, `valid_tokens_per_second`, `supervised_tokens_per_second`, per-GPU peak memory, and rank-workload spread together. Packing removes padding but changes attention shapes and can add per-sample kernel overhead, especially for short SFT conversations; a speedup is not guaranteed.
