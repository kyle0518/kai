# 遞迴多 token 預測（MTP）

KAI 原本只使用 Qwen3.5 的 MTP block 一次，所以真的只多算 **第 2 個未來 token** 的 loss。但 [Qwen3.5-2B 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-2B) 說 MTP 做過多步訓練，而[模型設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json)只附一個實體 MTP 層。[vLLM 的 Qwen3.5 實作](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)會按草稿步數循環選層。新版 KAI 改成**重用同一個原廠 block**，不為每一步複製權重。[DeepSeek-V3](https://arxiv.org/html/2412.19437v2#S4.SS2)的正式訓練也是只多預測一步；短不是做錯，而是原本只選了這個深度。

```text
主幹 h[t]   ─── 共用 LM head ──> x[t+1]（主 loss）
h[t] + x[t+1] 的 embedding ── 共用 MTP ──> s1 ── LM head ──> x[t+2]
s1   + x[t+2] 的 embedding ── 同一個 MTP ─> s2 ── LM head ──> x[t+3]
```

每跳只給當時已知的前綴與上一個真實 token，不會把答案本身餵給該預測。CPT 不跨文件或視窗；SFT 只對最後一則受監督回答與結束 token 算 loss。各跳的輔助 loss 加總後依該次抽中的步數取平均，再乘上 `--mtp-weight` 加到主 loss，以相同的全域主目標 token 數正規化。反向重算 MTP block 和詞表 loss；共享 LM head 每批最多投影 128 個目標位置。多一跳會多算，但不多存一套 block 權重。

用 `./kai train … --mtp` 時，每次更新會分開顯示 `NTP loss` 和 `MTP loss`，並寫入 `metrics.jsonl` 的 `ntp_loss`、`mtp_loss` 和原本的總 `loss`。MTP loss 先對各預測步取平均，再與 NTP 使用相同的全域監督 token 數正規化，顯示的是尚未乘權重的數值。訓練仍使用 `總 loss = NTP loss + mtp_weight × MTP loss`，驗證仍只量 NTP。

| 參數 | 預設 | 作用 |
| --- | --- | --- |
| `--mtp` | 關閉 | 訓練原廠 MTP 分支，或只訓練文字主幹。 |
| `--mtp-min-depth` | `1` | 隨機抽取的額外預測步數下限。 |
| `--mtp-max-depth` | `2` | 隨機抽取的額外預測步數上限；範圍可設在 1–3。 |
| `--mtp-depth N` | 不設定 | 手動固定深度，不可和上下限一起用。 |
| `--mtp-weight` | `0.3` | 輔助 loss 平均的權重。是 KAI 的起點，不是針對你的資料實測的最佳值。 |

```bash
./kai plan cpt --data data/cpt --mtp
```

支援 CPU／CUDA 的 Dense、Loop 全量 CPT/SFT，CUDA／CPU 可用 DDP、FSDP2，CUDA 雙卡分層請用串行 MP。Dense 全量 QAT 仍可用。MP pipeline、TPU、RL 不走這個分支。不開 MTP 時，既有訓練方式不變。

Checkpoint 會存訓練後的分支。跨階段用 `--init-full` 可切換開關或深度；前一階段沒用 MTP 時，從原廠權重載入分支。每次 optimizer 更新在上下限之間等機率抽一次，當次更新的所有微批次和 rank 共用。抽樣由 seed 和已完成更新數決定，所以續跑不會重抽前面的步數。續跑時省略深度旗標，會沿用 checkpoint 的固定深度或抽樣範圍。若是更早、不支援遞迴的舊 MTP，請用原本寫出 checkpoint 的程式版本；符合條件的跨階段移轉仍可用舊分支權重。

推論可選用 MTP 的第一步預測當草稿，與訓練深度無關。主模型驗證每個草稿；不採用時，會回復 KV、DeltaNet 和 PLE 快取。用 `./kai bench-generate --model Qwen/Qwen3.5-2B --mtp` 測速，或用 `./kai eval --full-run … --mtp` 評估已訓練 checkpoint。此路徑需要快取，支援無補齊的單序列 greedy decoding。實際速度取決於草稿接受率、核心實作與硬體；不更動量化匯出。
