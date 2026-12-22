# Recurrent multi-token prediction (MTP)

KAI previously used its native Qwen3.5 MTP block once, to predict the token at `t+2`. The [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) describes multi-step MTP, and its [config](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) provides one physical MTP layer. [vLLM's Qwen3.5 implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py) selects the block by draft step modulo block count. KAI now trains the same block recurrently rather than allocating a second set of weights. [DeepSeek-V3](https://arxiv.org/html/2412.19437v2#S4.SS2) used one extra training prediction; a short horizon is a valid design, not a limit of MTP.

```text
Text backbone h[t]  ── tied LM head ──> x[t+1] (primary loss)
h[t] + embedding(x[t+1]) ── shared MTP ──> s1 ── tied LM head ──> x[t+2]
s1   + embedding(x[t+2]) ── same MTP ────> s2 ── tied LM head ──> x[t+3]
```

Each step sees only its prefix and the previous true token. The target token is never an input at that prediction position. CPT never crosses a document/window boundary; SFT only scores the final supervised answer and its terminator. KAI takes the mean of the auxiliary loss sums at the chosen depths, multiplies it by `--mtp-weight`, and adds the primary loss, using the same global primary token count. The block and vocabulary loss are recomputed during backward; the tied head projects at most 128 target rows at a time. Extra steps cost compute, not extra block weights.

With `./kai train … --mtp`, every optimizer update displays `NTP loss` and `MTP loss` separately and records `ntp_loss` and `mtp_loss` alongside the total `loss` in `metrics.jsonl`. MTP loss is averaged across the selected horizons and divided by the same global supervised-token count as NTP, before applying `--mtp-weight`. The objective is still `loss = ntp_loss + mtp_weight × mtp_loss`. Validation still measures NTP only.

| Option | Default | Meaning |
| --- | --- | --- |
| `--mtp` | Off | Train the pretrained branch, or train just the text backbone. |
| `--mtp-min-depth` | `1` | Lower bound of the sampled extra prediction steps. |
| `--mtp-max-depth` | `2` | Upper bound of the sampled extra prediction steps; the supported range is 1–3. |
| `--mtp-depth N` | Unset | Fix the depth instead of sampling. Do not combine with the bounds. |
| `--mtp-weight` | `0.3` | Weight for the mean auxiliary loss. This is a KAI starting value, not an optimum established for your dataset. |

```bash
./kai plan cpt --data data/cpt --mtp
```

Supports Dense and Loop full CPT/SFT on CPU/CUDA, including DDP, serial CUDA model splitting and FSDP2. Dense full QAT can still use MTP. MP pipeline, TPU and RL do not use this path. Without MTP, ordinary training is unchanged.

The checkpoint stores the trained MTP tensors. A new stage can enable MTP, disable it, or change depth with `--init-full`; enabling it after a stage without MTP starts from the official branch weights. Draw one depth uniformly per optimizer update, shared by all microbatches and ranks. The draw depends only on the training seed and completed optimizer updates. Resume keeps the checkpoint’s fixed depth or range if the depth flags are omitted. For checkpoints using the older pre-recurrent scheme, use the source revision that wrote them; an eligible stage transfer can reuse the weights under the new objective.

Optional speculative generation uses one proposal from the first MTP horizon, independent of training depth. The main model verifies every proposal, and rejected drafts are removed from its KV, DeltaNet and PLE histories. Test it with `./kai bench-generate --model Qwen/Qwen3.5-2B --mtp`; use `./kai eval --full-run … --mtp` to evaluate a completed KAI checkpoint. The path currently supports unpadded single-sequence greedy decoding with caching. Speed depends on the draft acceptance rate, kernel and hardware. Quantized export is unchanged.
