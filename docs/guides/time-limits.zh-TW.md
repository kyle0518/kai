# 自動備份 checkpoint 與限時訓練

[首頁](../../README.zh-TW.md) · [English](time-limits.md) · **繁體中文**

## 設定 Hugging Face（選用）

先建立**私人**模型 repo，用有寫入權限的 token 登入，再在訓練終端指定目的地：

```bash
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

啟用私人 Hub 備份後，CPT、SFT、RL 或 QAT 會在每次排程存檔成功、保險計時存檔、正常完成或明確要求限時暫停時，將可續跑的本機 `checkpoint.pt` 以單一原子 commit 發布至 Hub。遠端路徑為 `kai-checkpoints/<stage>/latest/<stage>-checkpoint.pt`，並附上記錄 SHA-256 與檔案大小的 `checkpoint.backup.json`。若 checkpoint 記有最佳模型，同一 commit 也包含相符且已核對的 `checkpoint.best.pt` 與 `checkpoint.best.json`；下一份無最佳模型的備份會移除最新目錄中先前的最佳檔案。收據保存 commit 和檔案路徑，仍可取回舊版。本機檔名不變。可用 `--hf-repo OWNER/PRIVATE_MODEL_REPO` 指定目的地，也可加 `--no-hf-upload` 讓單次訓練略過環境變數所指定的 repo。僅登入不會啟用備份。KAI 在訓練前和上傳前都會確認目的地是已存在的私人模型 repo，且只傳 checkpoint 及其必要旁檔，不傳語料或整個 run 目錄。正常完成時同一個 commit 也會發布已核對的訓練 signature（精簡版 `run.json`）與 `summary.json`，原始工作階段消失後仍可接續下一階段。預設每次排程存檔都上傳；`--hf-upload-every 2` 改為每兩次排程存檔上傳（`--save-every 50` 時即每 100 步），`--hf-upload-every 0` 只在完成、保險計時存檔或限時暫停時上傳。多卡等 rank 0 完成上傳，不額外複製一份大型存檔。定期上傳失敗會保留本機 checkpoint，提示警告並在下次排程備份重試；若有先前已確認的遠端版本，仍可從該版本續跑。最新成功的定期備份收據是 `backup.periodic.json`，最近一次嘗試為 `backup.periodic-attempt.json`。限時暫停預留時間不會被可選的定期上傳使用。

## 保險計時：到點存一次檔，繼續訓練

`--checkpoint-after 4h`（或同義的 `--time-limit 4h`）從指令啟動開始計時。到四小時後，於第一個安全的成功 optimizer 更新邊界強制存一次可續訓的 checkpoint，**不會提前預留時間，也不會停止訓練**。不需要 Hugging Face；若已設定私人 repo，即使還未達 `--hf-upload-every` 的週期，也會立即上傳。若這個更新已完成一般排程或終端驗證前的存檔，直接沿用同一份 checkpoint；已確認上傳同一份存檔時，也沿用該收據，不重複寫檔或上傳。既有 checkpoint 保留規則仍適用，不另外固定保存一份大型存檔。

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --checkpoint-after 4h
```

存檔與已設定的上傳完成後才繼續訓練。可查看 `backup.timer.json` 及 `checkpoint_timer` 指標／摘要，確認實際 optimizer 步數、經過時間與已驗證的遠端 revision。若上傳失敗，本機 checkpoint 仍有效，訓練繼續；先前確認的遠端備份仍可使用。若訓練先完成，正常終端備份即可。不會中斷執行中的更新，實際存檔可能晚於指定時間；續訓時若再次指定，會從新指令啟動重新計時。

## 明確要求在期限前安全暫停

例如 GPU 使用時段是四小時，先預留最後儲存與上傳的時間：

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --stop-after 4h --upload-buffer 20m
```

範例使用上一節的 repo；環境變數未設定時，改傳 `--hf-repo`。計時從啟動訓練指令開始，不是從第一次權重更新開始。另開指令完成的事前安裝不算在這個時限內，`--nproc` 則會將原始啟動時間傳給各訓練程序。支援 `7200`、`90s`、`20m`、`4h`、`1:30:00` 等格式；**只有 `--stop-after`** 預設預留總時限 20% 或 15 分鐘，取較短者。舊版本的 `--time-limit ... --upload-buffer ...` 會提示改用 `--stop-after`，不會默默提前停止；兩種計時模式互斥。

接近預留時間時，KAI 不再開始新的工作，以原子方式儲存可續跑的 `checkpoint.pt`，再將該 checkpoint 世代一併發布。限時暫停不等於該階段完成；若提前正常跑完，則上傳最後的 checkpoint。DDP 只有 rank 0 儲存與上傳；FSDP2 則由所有 rank 一起匯集分片狀態，並等到 rank 0 完成寫入與上傳，再接收同步的上傳結果。若 checkpoint 集體通訊失敗，KAI 會關閉分散式程序群組，讓其他 rank 一起失敗而不是卡住。每個 rank 會在輸出目錄寫下 `pause-failure-<start>-<step>-rank-<rank>.json`，讓所有 rank 都能同時報告原始例外與本機的集體通訊錯誤。限時暫停看 `pause.json`，正常完成看 `backup.json`。KAI 只有在核對遠端 commit、所有檔案路徑與大小（及 Hub 有提供時的校驗碼）後，才會寫入 `remote` 欄位。

正在運算的步驟、啟動或下載模型、以及很慢的磁碟作業，都不能安全強制中斷。KAI 在更新步驟之間（也在驗證批次或 RL 抽樣之間）檢查時限，並參考先前步驟的時間，避免太晚開始。如果第一次更新或上傳本身就比預留時間長，無法保證準時終了。建議先快取模型並實測上傳速率；以持續 100 Mbit/s 上傳 7 GiB，光傳輸約需十分鐘，還沒算存檔與驗證。有最佳 checkpoint 時，上傳量可能約加倍，使用 `--save-best` 時請多預留時間與下載快取的磁碟空間。

選用的週期性驗證與最佳 checkpoint 寫入也會在所有 DDP／FSDP2 rank 一致檢查時間預算。若實測估計放不進去，KAI 會標成 `periodic_deferred` 或 `best_checkpoint_deferred` 並繼續訓練；只是估計放不進去，不會單獨造成暫停。在還沒有 checkpoint 寫入時間樣本前，選用的最佳 checkpoint 會先延後，不冒險猜測。一般與終端 checkpoint 儲存流程不變。最終驗證不屬於訓練時間預算的強制檢查範圍，但選用的最終最佳 checkpoint 寫入仍可延後。

## 重試或續跑

若上傳或核對失敗，指令會報錯並保留本機 checkpoint。正常完成的階段也會保留本機摘要。不需要重訓即可重試：

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

重試時會從 checkpoint 旁的 `run.json` 判斷原始階段。如果移動了 checkpoint 卻沒有一起移動該檔案，請依原始階段加上 `--stage cpt`、`--stage sft`、`--stage rl` 或 `--stage qat`。移動或重試備份時，請將普通 checkpoint 所引用的最佳 checkpoint 和旁檔一起保留；缺檔或不相符時 KAI 會拒絕發布。

開新的訓練時段時，先登入，沿用相同的 KAI Git 版本、切分好的資料及相容的裝置設定，並換新輸出目錄：

```bash
hf auth login
./kai train cpt --resume YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

`--resume` 的 repo 預設也是這次的備份目的地，不需重填 `--hf-repo`。它會先鎖定該 repo 的最新 commit，再從同一 commit 下載該階段的整組備份、核對 SHA-256 後讀出底模、架構、優化器與目前步數。`--max-steps` 是累計上限；同階段續訓時，checkpoint 已包含原父模型的 lineage，不必再載入原父模型權重；如果明確指定 `--init-full`，仍須符合原記錄。省略時會還原已記錄的明確 CUDA 混合精度與 TF32 設定。請選擇相容的裝置與 DDP／FSDP2 設定，並重填未記錄的自訂參數；設定不同時，KAI 會拒絕精確續訓。若新指令需要保險計時可傳 `--checkpoint-after`，需要安全停訓期限才傳 `--stop-after`。不想更新 HF 可加 `--no-hf-upload`。

## 還原已完成的階段以銜接下一階段

若原工作階段消失，將已完成的私人備份還原成新的本機 run 目錄：

```bash
mkdir -p runs
./kai restore-run --repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO --stage cpt --output runs/cpt-restored

./kai train sft --data data/sft --init-full runs/cpt-restored --output runs/sft-01
```

加上 `--revision COMMIT` 即可指定收據中已完成的確切版本。還原會核對 manifest、必要 metadata 與 checkpoint 校驗碼，再整體發布新目錄。定期 checkpoint 或限時暫停不等於完成階段；舊版僅有 checkpoint 的備份仍可續訓，但沒有原 metadata 無法還原成經驗證的完成 run。請預留下載快取與還原檔案的磁碟空間。

FSDP2 除顯存外，還需要足夠的主機 RAM：CUDA 分片前每個 rank 先載入完整 FP32 文字模型，儲存可移植 checkpoint 的匯集過程也需 host RAM。Plan 會排除估計不足的配置，Train 在各 rank 開始載入權重前會再檢查。

要手動取回更早的備份，依收據的 `remote.repo`、`remote.revision`、`remote.files` 中每個路徑與 `remote.manifest` 執行 `hf download OWNER/REPO CHECKPOINT_PATH [BEST_PATH SIDECAR_PATH] [RUN_PATH SUMMARY_PATH] MANIFEST_PATH --revision COMMIT --local-dir restored`；請以紀錄中的路徑取代預留文字，只有未包含最佳模型時才省略該兩個參數。保留同目錄的所有檔案，再以 `--resume LOCAL_CHECKPOINT` 指向普通 checkpoint。手動下載不經 KAI 的 Hub 世代驗證。舊版沒有 manifest 的備份若不需要驗證引擎的最佳模型狀態，仍可依檔案大小核對後續跑；若記有最佳模型，必須從原本本機 checkpoint 和相符最佳檔案重新備份，KAI 不會拿其他世代的最佳檔案替代。請使用產生該 checkpoint 的程式版本。新版入口不會自動搜尋舊備份目錄。只使用信任的私人 repo；不會上傳語料或 Git 程式碼。
