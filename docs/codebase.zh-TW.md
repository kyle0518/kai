# 程式碼地圖

先從 [`kai_model/forward.py`](../kai_model/forward.py) 看實際執行的 Transformer。模型套件不依賴訓練流程。

| 想了解什麼？ | 從這裡看 |
| --- | --- |
| 四個功能怎麼接到 Qwen？ | [`kai_model/architecture.py`](../kai_model/architecture.py) 的 `compose_model`。 |
| Token 怎麼走完主幹？ | [`kai_model/forward.py`](../kai_model/forward.py) 的 `CachelessBackbone.forward`。順序是嵌入 → 位置與遮罩 → 選用 N-gram 查表 → 執行各主幹層 → 最後的正規化。接著 Qwen 原生的語言模型 head 產生 logits。沒有改動主幹的 Dense 保留原生 forward。 |
| 每個功能的實作在哪？ | [`ple.py`](../kai_model/ple.py) 查表與注入；[`gated_residual.py`](../kai_model/gated_residual.py) 控制各層內的寫回；[`dual_loop.py`](../kai_model/dual_loop.py) 執行序列化的兩個可變長度核心並各自合併；[`mtp.py`](../kai_model/mtp.py) 計算額外的預測與訓練 loss。 |
| `./kai train` 怎麼接到模型？ | [`kai`](../kai) → [`training/cli.py`](../training/cli.py) → [`training/train.py`](../training/train.py) → [`training/full.py`](../training/full.py) 的 `create` 呼叫組裝入口並安排裝置。 |
| 備料、規劃、評估跟測試在哪？ | [`training/prepare_stage.py`](../training/prepare_stage.py) 備料、[`training/plan_training.py`](../training/plan_training.py) 規劃硬體、[`evaluation/`](../evaluation) 評估 checkpoint 與評分、[`tests/`](../tests) 離線驗證。 |

四個都開時：Qwen token 嵌入 → 第 1 到第 6 組（每組 3 個 DeltaNet 和 1 個 Attention）→ 最後的正規化 → 下一 token head，MTP 在訓練時另外計算未來 token 的 loss。預設 2B 配置下，第 3、4 組各多跑一輪再合併；其他深度與 `--loop-layers N` 則使用序列化的中央區間。全新 Dense PLE 在 L0 與兩個實際核心邊界注入（預設 2B 為 L0／L8／L16），重跑同一層時不再注入。主幹 Gated Residual 作用在各實體層內，重跑時也會套用。

本地 CPU 驗證：

```bash
python -m unittest tests.test_architecture tests.test_dual_loop tests.test_gated_residual tests.test_ple tests.test_mtp
```
