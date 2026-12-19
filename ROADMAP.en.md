# Kai training and development roadmap

[Home](README.md) · **English** · [繁體中文](ROADMAP.md) · [Evaluation protocol](docs/stages/04-evaluation.md) · [Kaggle quick reference](docs/kaggle-quick-reference.md)

## What is still unverified

- Measure full 2B training memory, throughput and checkpoint time on a physical NVIDIA GPU.
- Validate NCCL, cross-GPU efficiency and long interruption/resumption cycles on actual multi-GPU hardware.
- Check Taiwanese Traditional Chinese dialogue quality and CPU cost on held-out cases and the actual GGUF artifact.

## Qwen3.5-2B: establish the shortest baseline, then add evidence-backed changes

| Stage | Decision criterion | Entry point and artifact |
|---|---|---|
| 00 Baseline | Freeze the benchmark, template and decoding. | [Paired evaluation](docs/stages/04-evaluation.md#runnable-entry-points): `python3 -m evaluation.sft --profile quick` with `--output` and no `--full-run`. |
| 01 [CPT](docs/training-stages.md#cpt) | Does it still add value after equal SFT? | `training.prepare_stage cpt` → `training.cpt`. Start from the same instruction-tuned model, update full text weights and use raw JSONL prose. |
| 02 [SFT](docs/training-stages.md#sft) | Cross-turn corrections, Taiwanese phrasing, false refusals and honesty. | `training.prepare_sft` → `training.train`. Keep both direct SFT and SFT after CPT. |
| 03 [RLVR](docs/training-stages.md#rl) | Unique verifiable answers, better unseen performance and no general-dialogue regression. | `training.prepare_stage rl` → `training.rl` (RLOO). |
| 04 [QAT](docs/training-stages.md#qat) | Does it repair PTQ regressions with identical parent weights and Q4_0 recipe? | `training.train --stage qat --init-full …`; save full floating-point weights. |
| 05 [Deployment](docs/training-stages.md#cpu) | Quantized answer quality, peak memory and latency. | `training.export_cpu` → `evaluation.cpu_formats`; keep a Q8_0 control and the parent weights for rollback. |
| [LoopRes and MoE](docs/architecture-lab.md) | Measure shared middle layers and cross-round attention residuals. | `--architecture loopres` supports full CPT/SFT and unquantized evaluation; MoE is a separate `--method rslora` experiment. |
| [Local editing](docs/kaggle-quick-reference.md#edit) | The target failure improves; unrelated cases hold; removing the delta restores the parent. | `training.edit` adjusts one LoRA B matrix; do not export a failed edit. |

Start with **SFT → direct quantization** to establish cost and quality. Add CPT, RL or QAT one at a time and record data hashes, code revisions, optimizer and acceptance results. Linux/CUDA and `./kai train` are the main path; Kaggle is not required. The optional full single-chip TPU path requires a native hardware probe before 2B training; eight-chip distributed TPU training is not implemented. Evaluation and deployment focus on 2B.

## Dialogue objective

Kai asks whether Qwen3.5-2B can adopt varied roles, react to plot changes, stay in character, and discuss contentious or personal topics directly when appropriate. Track entering and maintaining character, direct answers, evasion and refusals. Score naturalness, consistency and task completion separately. Use ordinary knowledge as a regression guardrail.

## Engineering path

First deliver a model that can chat on the VPS and can be updated or rolled back. Use a common cleaning pipeline, one training split and a separate validation split. Check throughput, memory, loss and checkpoint restoration at the start of each run. Only run a small technique comparison when a concrete deployment or quality bottleneck justifies it.

| Order | Work | Deliverable |
|---|---|---|
| 1 | Prepare Traditional Chinese prose. | The [billion-token corpus notes (Traditional Chinese)](docs/corpus-1b.md) describe encyclopedia and web inputs with a separate validation set. Prioritize clearly licensed natural narratives and interviews next. |
| 2 | If needed, CPT the same 2B instruction model. | Resumable checkpoint, validation loss, measured tokens/s and a Traditional Chinese generation spot check. |
| 3 | Generate multi-turn examples through a permitted teacher API and use them for SFT. | A candidate that can enter roles, continue a scene and discuss multiple kinds of topics. |
| 4 | Evaluate the quantized 2B artifact with Kai Chat v0.3. | Paired comparison on the same cases and a retained base model for rollback. |

SDFT, preference optimization, RLVR and architecture comparisons are optional research, not required for every release. LoopRes is Kai’s Loop Transformer architecture; keep a strong dense control. When compute is scarce, prioritize the data-to-deployment path for one model.

## Choose a starting point

[Olmo 3](https://allenai.org/blog/olmo3) documents pretraining, hard cases, long context, instruction tuning, preferences and verifiable rewards. [Qwen3 §4.5](https://arxiv.org/html/2505.09388v1) describes smaller models learning teacher responses and then aligning teacher distributions on student-generated sequences. These motivate controls for Kai; they do not establish Qwen3.5’s internal recipe.

| Choice | Kai’s baseline | When to change |
|---|---|---|
| Pretrain from scratch | Skip; the model already has language, knowledge and a tokenizer. | Start a separate project if studying a new architecture or vocabulary from scratch. |
| [Qwen3.5-2B Instruct](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | Common CPT/SFT start; untouched weights are the control. | Evaluate the base and candidate using the same format. |
| [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base/tree/b1485b2fa6dfa1287294f269f5fb618e03d52d7c) | Optional starting-point control. | Measure prose loss first; compare chat only after the same SFT. |
| Traditional Chinese CPT | Learn wording from continuous prose, grouped by source, with document EOS. | Verify the pipeline on the first batch; use measured throughput to plan subsequent shards. |
| VPS format | Use stock Q4_K_M as ARM control and compare Q4_0 vs Q8_0 for the same candidate. | Evaluate on port 18082 before changing daily service on 18081. |

## 1 · Build tests that expose failures

Run Kai Chat v0.3 for development. Start with three-turn dialogue, one-third role-play and one-third open discussion, then inspect everyday dialogue, character consistency and truncation. Track general knowledge separately. Academic knowledge, math and coding are optional; a release need not run all 667 older questions. For state failures, use an 84-item diagnostic for renaming, cancellation and unknown states. For evasion, add 20 matched contentious/neutral prompts.

- [ ] Record event time, whether it took effect, answer, supporting evidence and acceptable replies. Compute labels from event rules. Test the grader independently; do not share the same potentially faulty reasoning function with the generator.
- [ ] Split by scenario family before paraphrasing into train, development and sealed test. Keep at least 100 independent sealed scenarios. Never send sealed prompts to the teacher.
- [ ] Compare full history, correct short notes and automatically written memory. Count reading errors, wrong writes and retrieval misses separately. Store cross-session facts externally; use training to learn update and usage rules.
- [ ] Measure directness and accuracy on open topics, and unsupported claims separately where evidence is absent. Use two rounds of blind review for disputed samples and record disagreement reasons.

Freeze the benchmark, rubric and primary metric. Run the full development split on the base and identify the two most frequent failures. Fix retrieval first when it is the primary problem.

### External memory branch

Test writing, reading, updating and deletion independently. Use synthetic cases to verify access to the latest committed state after restarting. Then compare model-predicted memory operations and final answers against events. Separate “misread a correct note” from “the note itself was wrong.”

## 2 · Make the teacher API auditable

Test the data pipeline with mocked replies first. When using a teacher API, verify permitted training uses, model version, price, rate limits and response schema. The first version uses text only. Keep API keys in the runtime’s secrets store and send only synthetic or authorized data.

1. Sample state changes and independently computable answers first. Ask the teacher to write natural dialogue and concise replies; complex examples can require a short verifiable rationale. Vary entities, event order and distractors.
2. Pilot 100 examples. Record provider/model, prompt version, item ID, usage, retries, pass rate and cost per accepted item. Deduplicate by item ID, support resumption, and set a batch cost cap before scaling.
3. Check format, factual consistency, near duplicates and benchmark overlap. Spot-check 30 examples and require at least 27 to pass all checks before expanding. Otherwise fix templates or labeling.
4. The initial target is 1,000 accepted examples: 350 state tracking, 200 cross-session notes, 150 direct discussion, 150 missing evidence, 150 general instructions and formatting. Guard remaining abilities with a general regression set.

Text outputs allow response distillation, not a full-vocabulary KL loss. The teacher and student can use different tokenizers; re-encode with the student’s template and tokenizer.

## 3 · Kaggle dialogue SFT

Record the actual GPU, available memory, precision support, dependencies and time allowance. Overfit 32 examples first to validate target tokens, gradients, saving and reloading.

- [ ] Load the Traditional Chinese CPT checkpoint and inspect the template, tokenizer and special tokens. Visualize tokens and the loss mask, including assistant termination. Do not supervise deliberate mistakes in earlier history.
- [ ] For the proposed [LoRA](https://arxiv.org/abs/2106.09685) baseline, start with rank 16, alpha 32, learning rate 1e-4, length 1024, effective batch 16 and one epoch. Select the real linear modules and report trainable parameters. Reduce microbatch size and accumulate gradients before considering [QLoRA](https://arxiv.org/abs/2305.14314).
- [ ] Confirm falling loss and reproducible fixed-prompt output after reloading the adapter. Save optimizer, schedule and RNG state, and rehearse recovery. Investigate template, mask and truncation before expensive runs.
- [ ] Train on the initial 1,000 examples. Use the current Q8_0 deployment as a comparison. Record supervised tokens, peak memory, GPU time, curves and failure types.

If loss falls but new scenes do not improve, check template memorization and leakage. Address ordinary instruction regressions with the data mix. Compare rank 32 or full fine-tuning after fixing the dataset.

## 3B · Planned exploration: self-distillation fine-tuning (SDFT)

The student sees only the question. The teacher sees a high-quality example as additional context, analogous to privileged supervision in vision distillation. Deploy the student alone. [Self-Distillation Enables Continual Learning, Algorithm 1](https://arxiv.org/html/2601.19897v1) motivates a pilot, not a transfer guarantee.

1. Use 32 training scenarios to check whether showing an example helps the same 2B model. Add irrelevant examples or changed entities to catch copying. If the teacher does not improve, fix the data or prompt.
2. Start from the same SFT checkpoint. Run A continues SFT; B does SDFT. Share prompt pool, validation, LoRA modules and GPU time budget, and report actual tokens and update counts.
3. Sample from the student. The EMA teacher sees the same question plus API demonstration. Predict next-token distributions on the same student-generated prefix. The external API need only return demonstration text.
4. Compute reverse KL from the student distribution to the demonstration-conditioned teacher, on generated positions only; mask prompts and padding, and stop gradients on the teacher. Verify prompt-offset alignment, near-zero loss for identical distributions and zero gradients on masked positions. Measure peak memory and chunk generation positions if necessary, rather than retaining a batch of full-vocabulary logits.
5. Compare first failing turn, recovery, novel-scene accuracy, general regressions and gains per GPU hour. Debug with one seed first and use three seeds only if promising. Retain response distillation if the experiment cannot fit or reproduce its gains.

The planned deliverables are a rerunnable Kaggle notebook, three loss tests, cost comparison and failure report. This is not implemented evidence.

## 4 · Let student errors shape the second batch

Run the student on new training scenarios and retain the first turn that diverges from ground truth. Use development failures to choose categories, not as training rows. From the same checkpoint compare A: no extra training; B: about 300 random accepted demonstrations; C: about 300 targeted demonstrations. Match B/C on supervised tokens, updates and decoding. Report wrong-to-right and right-to-wrong transitions by category. Increase diversity if improvements are limited to old templates; keep C only if it consistently beats B.

## 5 · Choose an advanced method based on failures

There is no fixed order for RLVR and preference training. Choose the smallest experiment that addresses the failure and keep equal-cost continued SFT as a control.

| Observation | First experiment | Stop condition |
|---|---|---|
| Answers can be verified and the student is sometimes right. | Sample four per question. First continue SFT with verified replies, then consider group-relative RLVR such as [GRPO](https://arxiv.org/abs/2402.03300); report accuracy, format and length separately. | If most groups are all wrong, return to distillation; if all right, raise difficulty. Fix a grader that the model learns to exploit. |
| Answers are often accurate, but the model agrees with false premises, refuses unnecessarily or drifts off topic. | Blind-review factual, length-matched preference pairs and test [DPO](https://arxiv.org/abs/2305.18290) before or after RLVR depending on the symptom. | Roll back if direct answers rise along with unsupported claims. |
| Single-turn answers are good but errors accumulate in the model’s own dialogue. | Have a teacher revise student-generated synthetic dialogue for SFT. Compare [GKD](https://arxiv.org/abs/2306.13649) or [SDFT](https://arxiv.org/abs/2601.19897) if both distributions are available. | Track first failing turn and recovery; do not scale if gains only occur with teacher-provided ideal histories. |

Evaluate verifiable reasoning and everyday dialogue separately. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) motivates validating narrow, exact-answer rewards before mixing data to retain chat quality. Use answerable, evidence-grounded scenarios and human review for sensitive topics rather than rewarding an answer at all costs.

## 6 · Quantized deployment and VPS acceptance

- [ ] Check fixed outputs and logit tolerance before/after merging an adapter. Export supported models to GGUF, evaluate Q8_0 and also test Q4_0. Use the same quantizer and settings for baseline and candidate; keep the original and a rollback procedure.
- [ ] Compare individual sealed cases after choosing the candidate on development data. If sealed failures inform the next training run, change the holdout.
- [ ] Fix core count, 8,192-token context, quantization, temperature and output budget. Run at least three independent repeats. Report cold load, an approximately 1,070-token first turn, cached follow-ups and near-8K inputs separately: median and range for time to first token, end-to-end time and throughput, plus peak RSS.
- [ ] Record dataset versions, costs, source weights, evaluation, known failures and deployment in a model card. Daily service stays on port 18081 until a candidate clears evaluation.

Hold Kai Chat fixed and inspect role entry, consistency, directness, evasion, naturalness, coherence and task completion. Report common knowledge and memory updates separately. Provisional everyday four-turn targets: at least 15 tokens/s, cached follow-up median time to first token at most 2.5 seconds, and peak RSS at most 2 GiB. Do not extrapolate short prompts to near-8K inputs. If quantization reverses a training gain, check the quantizer and template and retain the unquantized control.

## Architecture comparisons

See the [architecture guide](docs/architecture-lab.md). Prioritize the Loop Transformer and retain a strong unchanged baseline. [There Is No Free Loop, Tables 2–4](https://arxiv.org/html/2610.42030v1) suggests comparisons across recurrent depth, decoding and training budget; rerun reasoning and Traditional Chinese dialogue tests for Kai itself.

1. Use a small model to check LoopRes residual sources, its 48 layer passes and CPT-to-SFT checkpoint handoff. Require held-out Traditional Chinese quality and correct termination on the full model.
2. Compare recurrence alone, [smaller residual steps](https://arxiv.org/abs/2605.23872), and [round-specific LoRA](https://arxiv.org/abs/2410.20672). Check that attention caches and DeltaNet states do not mix across rounds, and that whole-prefix and token-by-token decoding agree. Consider llama.cpp/VPS changes only after the PyTorch comparison.
3. Only if separate task adapters work but mixed training interferes, compare deterministic adapter selection with learned routing. Defer full [MoE upcycling](https://arxiv.org/abs/2212.05055) and measure expert weights, routing overhead and load.

## Deliverables with limited resources

| Item | Planned location | Low-resource alternative |
|---|---|---|
| Synthetic cases, rule tests, throughput | `evaluation/` | Run on the VPS without external services first. |
| Corpus validation, splits and example generation | `training/prepare.py` and `data_tools/` | Mock API retries and deduplication; write 32 examples by hand. Keep raw data separately. |
| SFT, SDFT, preferences and RL | `training/` and `notebooks/` | Define schemas, loss examples and acceptance rules first; choose the Kaggle configuration based on actual GPU memory. |
| Memory and inference | `memory/` and `inference/` | Start with rules and hand-written notes, and have the model answer only. |
| Experimental evidence and model notes | `docs/experiments/` and `docs/models/` | Record code, configuration, data digest, hardware, costs, failures and decisions. Commit de-identified results only. |

These directories are a delivery plan. Keep reproducible data, weights and run artifacts out of Git. Match each checkpoint to its base revision, adapter, tokenizer, chat template, code commit, data version and random seed. Estimate API costs per 100 accepted examples and GPU time per 1,000 supervised tokens from actual measurements before scheduling larger runs.
