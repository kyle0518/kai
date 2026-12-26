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

驗證圖表會視情況包含 `validation_loss`、`validation_tokens`、`validation_tokens_per_second`、`validation_seconds`、`checkpoint_seconds`、`wall_seconds` 與 `validation_overhead_fraction`。Run 摘要另記驗證／checkpoint 總時間、額外開銷比例、校準輸入、延後次數與最佳 checkpoint 分數／步數。終端機 ETA 使用 wall time，不會把驗證與 checkpoint 工作從預計完成時間中隱藏。

## 續接同一張圖

同一階段用 `--resume OWNER/PRIVATE_MODEL_REPO` 或 `--resume runs/cpt-01/checkpoint.pt`，換新的輸出目錄，沿用同一份資料、訓練設定和 KAI 版本。換機時安裝 W&B 套件並登入有權限的帳號；原專案和 run ID 已寫在 checkpoint，不必重填。

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-02 \
  --resume OWNER/PRIVATE_MODEL_REPO --epochs 2 --max-steps 200
```

假設 checkpoint 是第 100 次更新，正常續跑會沿著原圖記第 101 次更新。若被強制中斷時 W&B 已收到比 checkpoint 更新的點，重跑那段仍會寫到本機，但不會覆蓋雲端歷史；超過舊的最大步數才繼續畫。登入或連線失敗不影響本機訓練，KAI 不會用另一個 run ID 代替。

`--no-wandb` 可讓本次只寫本機，checkpoint 仍保留原 run ID，之後可以再接回。`--init-full` 會開始不同的訓練階段；監控開啟時會另開一個 run，不把不同階段的步數混在同一條曲線。
