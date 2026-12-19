# 自動備份 checkpoint 與限時訓練

[首頁](../README.zh-TW.md) · [English](time-limits.md) · **繁體中文**

## 設定 Hugging Face（選用）

先建立**私人**模型 repo，用有寫入權限的 token 登入，再在訓練終端指定目的地：

```bash
hf auth login
export KAI_HF_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

CPT、SFT、RL 或 QAT 正常完成後，會上傳最後一份本機 `checkpoint.pt`。遠端路徑為 `kai-checkpoints/<stage>/<backup ID>/<stage>-checkpoint.pt`，例如 `kai-checkpoints/cpt/<backup ID>/cpt-checkpoint.pt`；本機檔名不變。可用 `--hf-repo OWNER/PRIVATE_MODEL_REPO` 指定目的地，也可加 `--no-hf-upload` 讓單次訓練略過環境變數所指定的 repo。僅登入不會啟用備份。Kai 在訓練前和上傳前都會確認目的地是已存在的私人模型 repo，且只傳 checkpoint，不傳語料或整個 run 目錄。定期 checkpoint 留在本機。

## 限定單次訓練時間

例如 GPU 使用時段是四小時，先預留最後儲存與上傳的時間：

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --time-limit 4h --upload-buffer 20m
```

範例使用上一節的 repo；環境變數未設定時，改傳 `--hf-repo`。計時從啟動訓練指令開始，不是從第一次權重更新開始。另開指令完成的事前安裝不算在這個時限內，`--nproc` 則會將原始啟動時間傳給各訓練程序。支援 `7200`、`90s`、`20m`、`4h`、`1:30:00` 等格式；預設預留總時限 20% 或 15 分鐘，取較短者。

接近預留時間時，Kai 不再開始新的工作，以原子方式儲存可續跑的 `checkpoint.pt`，再上傳一次。限時暫停不等於該階段完成；若提前正常跑完，則上傳最後的 checkpoint。DDP 只有 rank 0 儲存與上傳。限時暫停看 `pause.json`，正常完成看 `backup.json`。Kai 只有在核對遠端 commit、檔案路徑和大小後，才會寫入 `remote` 欄位。

正在運算的步驟、啟動或下載模型、以及很慢的磁碟作業，都不能安全強制中斷。Kai 在更新步驟之間（也在驗證批次或 RL 抽樣之間）檢查時限，並參考先前步驟的時間，避免太晚開始。如果第一次更新或上傳本身就比預留時間長，無法保證準時終了。建議先快取模型並實測上傳速率；以持續 100 Mbit/s 上傳 7 GiB，光傳輸約需十分鐘，還沒算存檔與驗證。

## 重試或續跑

若上傳或核對失敗，指令會報錯並保留本機 checkpoint。正常完成的階段也會保留本機摘要。不需要重訓即可重試：

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

重試時會從 checkpoint 旁的 `run.json` 判斷原始階段。如果移動了 checkpoint 卻沒有一起移動該檔案，請依原始階段加上 `--stage cpt`、`--stage sft`、`--stage rl` 或 `--stage qat`。既有備份會留在紀錄所指的路徑。

開新的訓練時段時，沿用原本的 Kai 版本、資料及優化器設定，換新的輸出目錄，並傳入 `--resume /path/to/checkpoint.pt`。Checkpoint 會帶回原始底模及版本，不必重填。從 Hub 下載時，用已驗證收據的 repo、路徑及版本，例如 `hf download OWNER/REPO kai-checkpoints/cpt/ID/cpt-checkpoint.pt --revision COMMIT --local-dir restored`。需要限時再重新傳 `--time-limit`；每次都是從本次啟動算起。Checkpoint 含模型與優化器狀態，請保持 repo 私人並只使用信任的檔案。
