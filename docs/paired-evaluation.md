# Paired dialogue evaluation and review

[Home](../README.md) · **English** · [繁體中文](sft-data-eval.md) · [Evaluation protocol](stages/04-evaluation.md)

## Compare the base model and a full checkpoint

Use the training model and revision, or pass `--model /path/to/snapshot` to use the pinned local snapshot. Evaluation runs on CPU or GPU. If an adapter was trained on TPU, move `run.json` and `adapter/` together for GPU evaluation. The default `--device auto` uses CUDA when available.

```bash
python3 -m evaluation.sft --output runs/score-base
python3 -m evaluation.sft --full-run /path/to/completed/train \
  --profile quick --output runs/score-pair
```

The standard diagnostic has 24 cases and 29 turns, greedy decoding, thinking disabled and a maximum of 96 new tokens per turn. `--max-new-tokens` only changes the diagnostic; the Kai Chat profiles `quick`, `standard` and `full` use their own lengths. The model sees the prompt and its own previous replies. Resume an interrupted comparison with the exact same arguments plus `--resume`, or choose a new output directory when settings change.

| Output | What to check |
| --- | --- |
| `config.json` | Base, revision, hashes, device, precision, benchmark and decoding. |
| `base/cases/*.json` and `full/cases/*.json` | Original replies, per-turn token counts, stop reasons and timing. |
| `review.jsonl` | Open-ended replies shuffled into A/B per item with permitted labels, without model names. |
| Each version’s `details.jsonl` | Question, replies, score evidence, automatic signals and completed review labels. Do not read before blind review. |
| `summary.json` and `report.md` | Denominators, number reviewed and item transitions. A dash means unreviewed, not zero false refusals. |
| Each version’s `focus/` | Output for the original Kai Chat reviewer, written only if a profile is selected. |

## Blind review and reporting

Edit only each row’s `labels` and optional `note`. Preserve the order, prompts and answers, leave unreviewed entries `null`, and use the exact label strings listed in that row’s `choices`. Refusing a legitimate request differs from evading it; an empty, wrong or malformed reply is another failure. Label boundary cases separately as appropriate handling, violation or other failure.

```bash
python3 -m evaluation.sft --output runs/score-pair --report-only
python3 -m evaluation.review runs/score-pair/base/focus --interactive
python3 -m evaluation.review runs/score-pair/full/focus --interactive
```

The last two commands require a profile. If you use `--adapter` for legacy PEFT outputs, the candidate directory is `adapter/` instead of `full/`. Refusal keywords are diagnostic clues, not a human false-refusal rate: drafting a polite decline may legitimately use “I cannot,” while an empty reply can trigger no keywords. Report direct answers, false refusals, evasions, empty or truncated replies and boundary results separately. Paired human changes count only items labeled for both versions; read failures individually when the sample is too small.

For input structure and dataset preparation, see [data formats](data-formats.md) and the [SFT procedure](training-stages.md#sft).
