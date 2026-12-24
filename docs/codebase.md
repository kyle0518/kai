# Codebase map

Read [`kai_model/forward.py`](../kai_model/forward.py) to follow the real transformer execution. The model package does not import the training runner.

| Question | Start here |
| --- | --- |
| Which features are attached to the base model? | [`kai_model/architecture.py`](../kai_model/architecture.py), `compose_model` |
| How do tokens go through the model? | [`kai_model/forward.py`](../kai_model/forward.py), `CachelessBackbone.forward`: embedding, positions/masks, optional N-gram lookup, physical decoder visits, final norm. Qwen’s native causal LM applies the output head after the backbone. Plain Dense keeps the stock HF path. |
| Where is each optional feature implemented? | [`ple.py`](../kai_model/ple.py): lookup and injection · [`gated_residual.py`](../kai_model/gated_residual.py): gated layer writes · [`dual_loop.py`](../kai_model/dual_loop.py): two serialized variable-length cores and their merges · [`mtp.py`](../kai_model/mtp.py): extra training predictions and loss |
| How does a run reach the model? | [`kai`](../kai) → [`training/cli.py`](../training/cli.py) → [`training/train.py`](../training/train.py) → [`training/full.py`](../training/full.py), `create` handles placement and calls `compose_model`. |
| Where are the other entry points? | [`training/plan_training.py`](../training/plan_training.py) for hardware planning, [`training/prepare_stage.py`](../training/prepare_stage.py) for data, [`evaluation/`](../evaluation) for checkpoint evaluation and metrics, [`tests/`](../tests) for offline tests. |

With all features on: Qwen token embeddings → decoder groups 1–6 (3 DeltaNet layers and 1 Attention layer per group) → final norm → next-token head plus MTP auxiliary losses during training. On the default 2B layout, groups 3 and 4 each repeat once before their own loop gate; other depths and `--loop-layers N` use the serialized central interval instead. New Dense PLE indices inject at L0 and the two actual core boundaries (L0/L8/L16 on default 2B), only on the first visit if a layer is repeated. Backbone Gated Residual acts inside every physical layer, including repeated visits.

To verify the model entry points on CPU from the checkout:

```bash
python -m unittest tests.test_architecture tests.test_dual_loop tests.test_gated_residual tests.test_ple tests.test_mtp
```
