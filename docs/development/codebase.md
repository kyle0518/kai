# Codebase map

Read [`kai_model/forward.py`](../../kai_model/forward.py) to follow the real transformer execution. The model package does not import the training runner.

| Question | Start here |
| --- | --- |
| Which features are attached to the base model? | [`kai_model/architecture.py`](../../kai_model/architecture.py), `compose_model` |
| How do tokens go through the model? | [`kai_model/forward.py`](../../kai_model/forward.py), `CachelessBackbone.forward`: embedding, positions/masks, optional N-gram lookup, physical decoder visits, final norm. Qwen’s native causal LM applies the output head after the backbone. Plain Dense keeps the stock HF path. |
| Where is each optional feature implemented? | [`ple.py`](../../kai_model/ple.py): lookup and injection · [`gated_residual.py`](../../kai_model/gated_residual.py): gated layer writes · [`dual_loop.py`](../../kai_model/dual_loop.py): two serialized variable-length cores and their merges · [`mtp.py`](../../kai_model/mtp.py): extra training predictions and loss |
| How does a run reach the model? | [`kai`](../../kai) → [`training/cli.py`](../../training/cli.py) → [`training/train.py`](../../training/train.py) → [`training/full.py`](../../training/full.py), `create` handles placement and calls `compose_model`. |
| Where are the other entry points? | [`training/plan_training.py`](../../training/plan_training.py) for hardware planning, [`training/prepare_stage.py`](../../training/prepare_stage.py) for data, [`training/chat.py`](../../training/chat.py) for optional Gradio checkpoint chat, [`evaluation/`](../../evaluation) for checkpoint evaluation and metrics, [`tests/`](../../tests) for offline tests. |

With all features on: Qwen token embeddings → decoder groups 1–6 (3 DeltaNet layers and 1 Attention layer per group) → final norm → next-token head plus MTP auxiliary losses during training. On the default 2B layout, groups 3 and 4 each repeat once before their own loop gate; other depths and `--loop-layers N` use the serialized central interval instead. New Dense PLE indices inject at L0 and the two actual core boundaries (L0/L8/L16 on default 2B), only on the first visit if a layer is repeated. Backbone Gated Residual acts inside every physical layer, including repeated visits.

To verify the model entry points on CPU from the checkout:

```bash
python -m unittest tests.test_architecture tests.test_dual_loop tests.test_gated_residual tests.test_ple tests.test_mtp
```

## Where to make a change

| Change | Owner | First tests |
| --- | --- | --- |
| CLI | [cli.py](../../training/cli.py) dispatches commands. [arguments.py](../../training/arguments.py) owns shared flags. [engine/options.py](../../training/engine/options.py) validates training options and calls the runner. [chat.py](../../training/chat.py) loads checkpoints and adapts the optional Gradio UI. | `test_cli`, `test_chat_ui`, `test_plan_training` |
| Data flow | [engine/examples.py](../../training/engine/examples.py) encodes and pads examples. [token_batching.py](../../training/token_batching.py) builds epoch plans. [update_stream.py](../../training/update_stream.py) feeds the training loop and samples timings. | `test_token_batching`, `test_prefetch` |
| Hardware | [engine/devices.py](../../training/engine/devices.py) probes devices and GDN. [full.py](../../training/full.py) places the model. [execution.py](../../training/execution.py) resolves packed backends. | `test_acceleration`, `test_execution_integration`, `test_verify` |
| Failures and evaluation | [engine/policy.py](../../training/engine/policy.py) sets skip limits and evaluation intervals. [validation](../../training/validation) owns dataset schedules, evaluation and reporting. | `test_skip_bad_batch`, `test_periodic_validation`, `test_validation_resume` |
| Checkpoints | [engine/signature.py](../../training/engine/signature.py) tracks active settings and sources. [engine/checkpoints.py](../../training/engine/checkpoints.py) writes and restores state. [data_cache_compat.py](../../training/data_cache_compat.py) handles reviewed transitions. | `test_best_checkpoint`, [resume matrix](resume-matrix.md) |

## Planning and measurement

[plan_training.py](../../training/plan_training.py) coordinates the search. In [planning](../../training/planning), follow `hardware.py` for inventory, `batching.py` and `workload.py` for trial shapes, and `layouts.py` and `choices.py` for selection. `trials.py` runs [isolated benchmarks](../../training/plan_benchmark.py) with optional reuse via `cache.py`. `commands.py` builds the training command and `display.py` formats terminal output.

When adding a performance option, check that the memory estimate, trial payload, emitted command, trainer and resume signature agree on the effective value. Use `./kai verify` to check numerical agreement and measure on the target hardware.

## Before submitting

Run the layout checks with the standard library. Run the targeted regressions in a training environment with pytest.

```bash
python -m unittest tests.test_repository_layout
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_execution_integration.py tests/test_verify.py tests/test_plan_training.py
```

- Keep shared helpers below the command modules. Neither package should import its own entry point.
- Every Python file under `engine` participates in checkpoint source tracking. To support an older version, verify update and cursor equivalence, preserve earlier hashes and add an exact migration with rejection tests.
- Keep instructions in `guides/`, contracts in `reference/`, engineering notes in `development/` and historical experiments in `research/`. Place the `.zh-TW.md` translation beside its English page. Update the [index](../README.md).
