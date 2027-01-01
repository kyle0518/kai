# Weights & Biases 訓練監控

[首頁](../../README.zh-TW.md) · [English](wandb.md) · **繁體中文**

[限時訓練與備份](time-limits.zh-TW.md)

## 啟用監控

先在 W&B 建好私人專案，啟用 KAI 的虛擬環境，再登入：

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PRIVATE_PROJECT
# 團隊專案可加：export WANDB_ENTITY=YOUR_TEAM
```

也可單次加 `--wandb-project YOUR_PRIVATE_PROJECT` 與 `--wandb-entity YOUR_TEAM`。不指定專案，新的訓練只寫本機 `metrics.jsonl`。啟用後會將每次權重更新的 loss、梯度大小、吞吐量等數值和驗證摘要傳到 W&B。DDP 只由主程序寫一次。KAI 不會把語料或 checkpoint 傳給 W&B，模型備份仍獨立走 Hugging Face。

CPT／SFT／QAT 的精簡圖表只呈現總 loss、NTP／MTP loss（有啟用時）、定期驗證 loss、學習率、梯度範數、每秒監督 token 數，以及裝置峰值記憶體（GiB，多卡取最大的 allocated peak，不只 rank 0）。RL 則呈現 policy loss、rollout 正確率／結束率、驗證率、學習率、梯度範數及裝置記憶體。主要 loss／吞吐量沿用原指標名稱。`optimizer_step` 保留為隱藏的橫軸，跳批計數與 MTP 深度也只保留為隱藏資訊。Epoch、資料列、token 計數、校準及詳細時間診斷仍完整保留於本機 `metrics.jsonl`，不另外自動產生線上圖表。Run 摘要仍記錄初始／最終驗證、驗證與 checkpoint 總時間、額外開銷、校準、延後次數與最佳 checkpoint 分數／步數。終端 ETA 仍採 wall time。

W&B SDK 的 hidden 設定會阻止自動產生這些指標的圖表；既有 workspace 已建立的圖表可能需手動隱藏。KAI 不刪除歷史指標、不修改 workspace，續訓仍沿用原 run ID。

## Mix 的學習率

每次成功更新都會記錄 `learning_rate`，即使未啟用 warmup 或 WSD。Mix 的這個數值是參考學習率，不代表各組都使用相同數值。各實際啟用的參數組在排程套用後的學習率也會寫入本機 `metrics.jsonl` 的 `learning_rate_groups`，並以 `learning_rate_group/<role>` 上傳至 W&B，例如 `learning_rate_group/attention`、`learning_rate_group/lastkv_gates`。未啟用的參數組不會有資料點，失敗或跳過的更新也不會上傳學習率資料點。

各組數值預設不自動建立獨立圖表。若要在同一張圖查看各組學習率，請在 W&B workspace 編輯既有 Learning Rate 線圖（或新增一張線圖），橫軸選 `optimizer_step`，Y 值同時選取所需的 `learning_rate_group/...` 指標；也可保留 `learning_rate` 當參考線。這是一次性的 workspace 設定，KAI 不會修改已儲存的配置。參閱 [W&B workspace 文件](https://docs.coreweave.com/products/wandb/track/workspaces)。舊有未記錄這些指標的資料點不會補登。

## 續接同一張圖

同一階段用 `--resume OWNER/PRIVATE_MODEL_REPO` 或 `--resume runs/cpt-01/checkpoint.pt`，換新的輸出目錄，沿用同一份資料、訓練設定和 KAI 版本。換機時安裝 W&B 套件並登入有權限的帳號；原專案和 run ID 已寫在 checkpoint，不必重填。

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-02 \
  --resume OWNER/PRIVATE_MODEL_REPO --epochs 2 --max-steps 200
```

假設 checkpoint 是第 100 次更新，正常續跑會沿著原圖記第 101 次更新。若被強制中斷時 W&B 已收到比 checkpoint 更新的點，重跑那段仍會寫到本機，但不會覆蓋雲端歷史；超過舊的最大步數才繼續畫。登入或連線失敗不影響本機訓練，KAI 不會用另一個 run ID 代替。

連續訓練 CPT 資料 A → B → C 時，使用 `--init-full` 接續上一份已完成的 CPT。W&B 沿用父 checkpoint 的 run ID，`optimizer_step` 橫軸累計更新步數（例如 A：1–100，B：101–180）；但新資料的**本機** optimizer、學習率排程及資料游標仍從 0 開始，不繼承 optimizer state。每筆記錄帶有 `cpt_dataset_number`、`cpt_dataset_sha256`、該資料的 optimizer step／attempt，可對照 checkpoint lineage。Checkpoint 保存 W&B 的全域 attempt 和 optimizer-step 偏移量，B 中斷後仍可接續。若 W&B 歷史超前於父 checkpoint，新資料段會接在遠端既有資料之後；同資料續訓則不覆蓋已上傳的資料點。舊版已經分成不同 run 的歷史不會合併，下一份資料接續直接父 checkpoint 所屬的 run。

`--no-wandb` 只讓這次執行不上傳，保留已有的 run ID 與偏移量，不補登先前未上傳的資料點。指定與繼承 run 不同的專案或 entity 會報錯。請勿讓多條 CPT 分支同時寫入同一個 run；若遠端已出現不同或更晚的資料段，KAI 拒絕混入歷史。CPT → SFT 等不同訓練階段仍開新 run。
