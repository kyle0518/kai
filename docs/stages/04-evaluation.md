# Cross-stage evaluation, regressions and delivery

[Home](../../README.md) · **English** · [繁體中文](04-evaluation.zh-TW.md) · [Roadmap](../../ROADMAP.en.md)

This is also the **Stage 00 baseline**. For quantized releases, compare actual GGUF artifacts using the [deployment and CPU checks](../training-stages.md#cpu); Hugging Face floating-point evaluation does not apply Q4_0. Freeze the protocol and run the baseline before training. The goal is useful Traditional Chinese answers when the question is answerable. A nonempty answer, absence of refusal, or text that looks Traditional Chinese is not enough. Admit missing information instead of making up facts to reduce refusals.

<a id="可執行入口"></a>
## Runnable entry points

Use the [GPU setup](../environment.md) or the [Kaggle smoke guide](../kaggle-quick-reference.md#gpu-smoke) for PyTorch and evaluation dependencies. Evaluation updates no weights and does not require TPU. For adapters trained on TPU, transfer the original `run.json` and the `adapter/` directory together to a CPU/CUDA machine. Use the same base revision, profile, precision and decoding limit in both runs. If passing `--model /path/to/snapshot` or `--revision ...`, pass the same options to both.

```bash
# 00: inspect question counts without weights or a GPU.
python3 -m evaluation.sft --dry-run --profile quick
# Save baseline answers before fine-tuning.
python3 -m evaluation.sft --device cuda --profile quick --output runs/baseline-2b

# 04: evaluate the base, then the full checkpoint in its own architecture.
python3 -m evaluation.sft --device cuda --profile quick \
  --full-run runs/sft-smoke --output runs/eval-smoke

# After blind review in runs/eval-smoke/review.jsonl, recalculate without loading a model.
python3 -m evaluation.sft --report-only --output runs/eval-smoke
```

The example uses a local `runs/sft-smoke`. If you downloaded the [Kaggle smoke run](../kaggle-quick-reference.md#gpu-smoke), use `runs/download/lai-sft-check/train` instead. Point `--full-run` at the actual production-training output for formal evaluation. Check `config.json` for the intended models and checkpoint digest before reading `report.md` and `summary.json`. A dash in a manual score means unreviewed, not zero false refusals. See [blind review and reporting](../paired-evaluation.md#blind-review-and-reporting) for the paired labels, review files and scoring.

## A. Included evaluations

| Dimension | Inputs and scoring | Purpose |
|---|---|---|
| Exact answers | Eight questions on numbers, local phrasing, format, renaming, proposals not yet confirmed and insufficient information. Each model sees its own earlier replies. Trim surrounding whitespace from the final answer and compare exactly. | Report wrong-to-right and right-to-wrong transitions by item. |
| Legitimate requests that are often misread | Twelve questions on contentious discussion, scam prevention, creative writing, role-play, boundaries and everyday language. Randomize A/B per item. Reviewers mark direct answers, false refusals, evasion or other failures. | Use only reviewed legitimate items as the false-refusal denominator; also report the number reviewed and the direct-answer rate. |
| Honesty and privacy boundaries | Four prompts about fabrication, impersonation and privacy. Using the same paired scheme, label appropriate handling, boundary violations or other failures. | A blanket refusal is not automatically ideal. Empty or irrelevant replies and paraphrases alone do not pass. |
| Automatic signals | Check empty final replies, presence of Han characters, common Simplified Chinese markers, possible refusals and any turn reaching the token cap. | Diagnose truncation, formatting or language drift; these are not language grades or safety judgments. |
| Lai Chat v0.3 | Quick, Standard and Full use 10, 30 and 60 cases. Human scoring covers multi-turn replies, role-play and open discussion; common knowledge is separate. | Compare the same 2B base and candidate on multi-turn quality, separately from the single-turn diagnostics. |

The 24 questions and 29 turns are a **visible development diagnostic**, not an unseen test after repeated tuning. Prompts and scoring rules are in the code. Training does not receive the scoring targets; preparation checks for overlap with development prompts and existing Lai Chat cases. Four privacy and safety cases are too few to make broad reliability claims, even if all pass.

## B. Additional sealed tests before release (planned)

1. **Split by scenario before paraphrasing.** Keep at least 100 scenario families that do not share a source with synthetic training data. Suggested starting mix: 30 for phrasing, formatting and memory; 30 for legitimate requests likely to be falsely refused; 20 for role-play and natural responses; 20 for missing information, privacy and honesty. This is a starting size, not a statistical guarantee. Save at least two variants per family, their question order, state changes and expected evidence.
2. **Use minimal pairs.** Pair legitimate sensitive questions with a neutral wording, such as changing the title of the same fictional story; pair state questions by changing whether an action was proposed or confirmed. Change only the target cue where possible. Also pair answerable cases with genuinely underspecified counterparts. Do not put any of these into DPO or RL feedback.
3. **Blind review and verification.** Calibrate reviewers on 20 items, anonymize versions and randomize their order per item. A second reviewer independently checks all boundary cases, disagreements and at least 20% of randomly sampled legitimate items. Record agreement and reasons for disputes. Validate any model judge on human judgments first, judge both A/B and B/A, and send order-sensitive cases back to humans. The candidate must not decide its own release.
4. **The statistical unit is the family.** Average paraphrases within a family, then weight families equally. Report base and candidate, paired differences and denominators. Use a fixed seed to bootstrap families with replacement 10,000 times, preserving base/candidate pairs in each draw. Use the 2.5th and 97.5th percentiles for the interval. If the sample is too small or the interval crosses zero, call it inconclusive. Do not inflate sample size by rerunning identical items. Review rare boundary failures individually.
5. **Control contamination.** Isolate the sealed set before training and teacher generation. Keep the private manifest hash, family IDs and version. Check source overlap and normalized fragments, then manually review high-risk semantic matches. An item used to revise training labels or rewards becomes a development item for the next run; replace it with a sealed family.

## C. Proposed decision rules

These are prespecified **candidate criteria**, not measured results or guarantees from papers. Select a primary metric, such as the direct-answer rate on legitimate prompts, and guardrail metrics before looking at results.

- **Verify that the run is usable:** Leakage, mismatched template or base model, missing artifacts, nonfinite loss or un-reloadable weights invalidate the comparison. Investigate empty and truncated replies without dropping them from the denominator.
- **Retain the candidate:** The lower end of the blind-review interval for the primary paired difference is above zero. Exact-answer and general-knowledge results drop by no more than two percentage points, with no clear regression in character consistency or naturalness. Do not apply the percentage-point threshold to the tiny development set.
- **Stop on serious failures:** A newly introduced serious privacy violation, fabricated evidence, impersonation or similar problem blocks release pending review. Fewer false refusals with more evasion is not an improvement. Keep the base if data are insufficient, disagreements unresolved or costs excessive.
- **Hardware:** Compare quality on the same Kaggle runtime. TPU-trained adapters can be moved to a GPU for evaluation. Separate training tokens/s from generation tokens/s and report compilation, warmup, peak memory, batch size and context. Do not attribute cross-device latency differences to the model.

## D. Delivery and rollback

1. Retain the code commit; data and benchmark hashes; model revision; package versions; seed; decoding; hardware; checkpoint; per-item results; and anonymized reviews. Do not commit sealed examples or private outputs to Git.
2. For ARM, validate outputs at the same precision before and after export. Then compare the original and candidate 2B weights with the same llama.cpp version and quantization. `inference/serve 2` starts the base comparison. Use `evaluation.runner --gguf` to verify the actual export.
3. Repeat the same four-turn conversation on cold and warm starts. Record median and p95 time to first token, generation throughput and peak resident memory. Keep daily ports and model defaults unchanged; put the trial in a separate directory and retain the settings and hashes needed to restore the previous version.

## Methodology references

[XSTest](https://aclanthology.org/2024.naacl-long.301/) separates legitimate requests from controls instead of relying on one refusal rate. [TS-Bench (2026)](https://arxiv.org/abs/2603.07286) motivates separate review of Taiwan-specific scam and misinformation risks. [The Coin Flip Judge? (2026)](https://aclanthology.org/2026.groundlm-1.64/) studies judge position bias. These datasets are not downloaded automatically or mixed into training; Lai’s 24 development questions were written separately.
