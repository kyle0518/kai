# Codebase map

Read [`lai_model/forward.py`](../lai_model/forward.py) to follow the real transformer execution. The model package does not import the training runner.

| Question | Start here |
| --- | --- |
| Which features are attached to the base model? | [`lai_model/architecture.py`](../lai_model/architecture.py), `compose_model` |
| How do tokens go through the model? | [`lai_model/forward.py`](../lai_model/forward.py), `CachelessBackbone.forward`: embedding, positions/masks, optional N-gram lookup, physical decoder visits, final norm. Qwen’s native causal LM applies the output head after the backbone. Plain Dense keeps the stock HF path. |
| Where is each optional feature implemented? | [`ple.py`](../lai_model/ple.py): lookup and injection · [`gated_residual.py`](../lai_model/gated_residual.py): gated layer writes · [`dual_loop.py`](../lai_model/dual_loop.py): two repeated groups and their merges · [`mtp.py`](../lai_model/mtp.py): extra training predictions and loss |
| How does a run reach the model? | [`lai`](../lai) → [`training/cli.py`](../training/cli.py) → [`training/train.py`](../training/train.py) → [`training/full.py`](../training/full.py), `create` handles placement and calls `compose_model`. |
| Where are the other entry points? | [`training/plan_training.py`](../training/plan_training.py) for hardware planning, [`training/prepare_stage.py`](../training/prepare_stage.py) for data, [`evaluation/`](../evaluation) for inference and metrics, [`tests/`](../tests) for offline tests. |

With all features on: Qwen token embeddings → decoder groups 1–6 (3 DeltaNet layers and 1 Attention layer per group) → final norm → next-token head plus MTP auxiliary losses during training. Groups 3 and 4 each repeat once before their own loop gate. New PLE indices inject after L0, L8 and L16 by default, only on the first visit if a layer is repeated. Backbone Gated Residual acts inside every physical layer, including repeated visits.

To verify the model entry points on CPU from the checkout:

```bash
python -m unittest tests.test_architecture tests.test_dual_loop tests.test_gated_residual tests.test_ple tests.test_mtp
```
