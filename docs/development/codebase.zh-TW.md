# 程式碼地圖

先從 [`kai_model/forward.py`](../../kai_model/forward.py) 看實際執行的 Transformer。模型套件不依賴訓練流程。

| 想了解什麼？ | 從這裡看 |
| --- | --- |
| 四個功能怎麼接到 Qwen？ | [`kai_model/architecture.py`](../../kai_model/architecture.py) 的 `compose_model`。 |
| Token 怎麼走完主幹？ | [`kai_model/forward.py`](../../kai_model/forward.py) 的 `CachelessBackbone.forward`。順序是嵌入 → 位置與遮罩 → 選用 N-gram 查表 → 執行各主幹層 → 最後的正規化。接著 Qwen 原生的語言模型 head 產生 logits。沒有改動主幹的 Dense 保留原生 forward。 |
| 每個功能的實作在哪？ | [`ple.py`](../../kai_model/ple.py) 查表與注入；[`gated_residual.py`](../../kai_model/gated_residual.py) 控制各層內的寫回；[`dual_loop.py`](../../kai_model/dual_loop.py) 執行序列化的兩個可變長度核心並各自合併；[`mtp.py`](../../kai_model/mtp.py) 計算額外的預測與訓練 loss。 |
| `./kai train` 怎麼接到模型？ | [`kai`](../../kai) → [`training/cli.py`](../../training/cli.py) → [`training/train.py`](../../training/train.py) → [`training/full.py`](../../training/full.py) 的 `create` 呼叫組裝入口並安排裝置。 |
| 備料、規劃、對話、評估跟測試在哪？ | [`training/prepare_stage.py`](../../training/prepare_stage.py) 備料、[`training/plan_training.py`](../../training/plan_training.py) 規劃硬體、[`training/chat.py`](../../training/chat.py) 提供選用 Gradio checkpoint 對話、[`evaluation/`](../../evaluation) 評估 checkpoint 與評分、[`tests/`](../../tests) 離線驗證。 |

四個都開時：Qwen token 嵌入 → 第 1 到第 6 組（每組 3 個 DeltaNet 和 1 個 Attention）→ 最後的正規化 → 下一 token head，MTP 在訓練時另外計算未來 token 的 loss。預設 2B 配置下，第 3、4 組各多跑一輪再合併；其他深度與 `--loop-layers N` 則使用序列化的中央區間。全新 Dense PLE 在 L0 與兩個實際核心邊界注入（預設 2B 為 L0／L8／L16），重跑同一層時不再注入。主幹 Gated Residual 作用在各實體層內，重跑時也會套用。

本地 CPU 驗證：

```bash
python -m unittest tests.test_architecture tests.test_dual_loop tests.test_gated_residual tests.test_ple tests.test_mtp
```

## 要改哪裡

| 要改的行為 | 實作位置 | 優先回歸 |
| --- | --- | --- |
| 共用 CLI 與階段參數 | [cli.py](../../training/cli.py) 分派指令，[arguments.py](../../training/arguments.py) 定義共用旗標，[engine/options.py](../../training/engine/options.py) 檢查訓練參數並呼叫執行函式；[chat.py](../../training/chat.py) 載入 checkpoint 並接上選用 Gradio UI | `test_cli`、`test_chat_ui`、`test_plan_training` |
| 排程與批次 | [train.py](../../training/train.py) 擁有訓練迴圈，[engine/examples.py](../../training/engine/examples.py) 編碼與補齊，[token_batching.py](../../training/token_batching.py) 建立 epoch 計畫，[update_stream.py](../../training/update_stream.py) 讀取資料與取樣計時 | `test_token_batching`、`test_prefetch` |
| GPU、模型與核心 | [engine/devices.py](../../training/engine/devices.py) 探測裝置與 GDN，[full.py](../../training/full.py) 組裝與放置模型，[execution.py](../../training/execution.py) 決定 packed 後端 | `test_acceleration`、`test_execution_integration`、`test_verify` |
| 失敗處理、驗證 | [engine/policy.py](../../training/engine/policy.py) 管理跳批與驗證間隔，[validation](../../training/validation) 負責資料集、排程、執行和彙總 | `test_skip_bad_batch`、`test_periodic_validation`、`test_validation_resume` |
| 存檔與續跑 | [engine/signature.py](../../training/engine/signature.py) 記錄生效設定與來源，[engine/checkpoints.py](../../training/engine/checkpoints.py) 負責存取與恢復，[data_cache_compat.py](../../training/data_cache_compat.py) 管理已驗證的舊版本轉換 | `test_best_checkpoint`、[續跑矩陣](resume-matrix.md) |

## 從規劃到實測

[plan_training.py](../../training/plan_training.py) 組合候選與輸出建議。[planning](../../training/planning) 內的 `hardware.py` 取得裝置與模型尺寸，`batching.py` 和 `workload.py` 決定工作量，`choices.py` 與 `layouts.py` 比較候選。`trials.py` 透過 [plan_benchmark.py](../../training/plan_benchmark.py) 啟動獨立程序，`cache.py` 處理測速快取。`commands.py` 產生可執行指令，`display.py` 格式化終端輸出。

新增效能開關時，檢查訓練參數、候選估算、測速 payload、產生的命令和續跑簽章是否使用同一個有效值。先用 [verify](../guides/verify.zh-TW.md) 核對數值，再看目標機器的速度和顯存。

## 修改後怎麼檢查

從專案根目錄執行。第一行只需 Python 標準函式庫，第二行需要訓練環境與 pytest。

```bash
python -m unittest tests.test_repository_layout
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_execution_integration.py tests/test_verify.py tests/test_plan_training.py
```

- 保持 `engine` 和 `planning` 的依賴方向。共用邏輯放在下層模組，避免回頭匯入指令入口。
- `engine` 內的 Python 檔案會自動納入來源簽章。若要支援舊 checkpoint，先證明更新、游標與資料順序等價，再新增精確的版本轉換與反例測試。保留舊版雜湊。
- 操作步驟放在 `guides/`，參數與模型契約放在 `reference/`，測試和實作說明放在 `development/`，實驗紀錄放在 `research/`。雙語頁面同目錄並列，繁中檔名加 `.zh-TW.md`。補上[文件索引](../README.md)的連結。
