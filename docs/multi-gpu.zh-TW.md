# 單卡、雙卡分層、DDP 與 FSDP2

[首頁](../README.zh-TW.md) · [English](multi-gpu.md) · **繁體中文**

[DualLoop](dual-loop.zh-TW.md) 讓每個四層核心和閘門留在同一張卡，支援專用分階段流水線。用 `lai bench-train` 在同一台機器比較序列 MP。


Lai 預設只用第一張可見 GPU。就算環境看得到兩張或更多，也不會自動拆模型或開啟 DDP。用 `CUDA_VISIBLE_DEVICES` 挑卡，用下列參數選訓練模式。

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | 不加多卡旗標，預設單卡。 |
| 單卡放不下，兩張合起來才夠 | `--parallelism mp`：把一份完整模型按層分到前兩張可見 GPU，降低單卡所需顯存。 |
| 每張卡都放得下，想提高吞吐 | `--parallelism ddp` 可搭配 `--nproc N`。DDP 讓每張卡各有一份完整模型，各自處理部分資料再同步梯度，不合併顯存。 |

```bash
# 用兩卡顯存放一份完整模型
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --parallelism mp

### 雙卡分層的流水線

全量 CUDA CPT/SFT 可用 `--parallelism mp-pipeline`：兩組 CUDA stream 最多多保留一個 decoder 微批，仍共用單一 tied LM head，並以原順序累積梯度。只剩一個微批時照串行執行。需設定 `--gradient-accumulation` 至少為 2，也要有額外顯存。`plan` 會納入這筆成本；顯存不足時可推薦串行版，或用 `--parallelism mp-pipeline`／`--parallelism mp` 限定想評估的分層版本。

# 用兩份模型分攤資料，提高吞吐
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --parallelism ddp --nproc 2 --gradient-accumulation 8
```

- 分層與 DDP 不能同時用。LoopRes 的 CUDA 全量 CPT/SFT 也可雙卡分層；反覆執行的 12 層保持在同一張卡，切分點只在迴圈之外。分層支援全量 CPT、SFT、RL、QAT；DDP 支援 CPT、SFT、QAT，不支援 RL 和實驗性 MoE。有自己的 launcher 時可用 `torchrun --standalone --nproc-per-node=2 ./lai train cpt --model Qwen/Qwen3.5-2B --parallelism ddp …`，不要再加 `--nproc`。直接用 `torchrun` 時，若需另填 `--revision`，請給完整 commit SHA；`--nproc` 可在啟動各程序前統一解析標籤或分支。
- DDP 的每次更新批次是卡數 × 每卡 batch × 累積步數。上面用 2 卡各累積 8 次，對齊單卡累積 16 次。
- 在 `run.json` 中，分層記錄為 `signature.placement=cuda-two-gpu-layer-split-v1`；DDP 記錄 `hardware.backend=nccl` 和 `signature.world_size`。`metrics.jsonl` 有每卡峰值；只有 rank 0 存 checkpoint。要精確續跑，保留原本的訓練模式和卡數。


`train` 不指定 `--parallelism` 時用單張卡。可選 `ddp`、`fsdp2`、`mp`（串行）或 `mp-pipeline`（流水線）。DDP／FSDP2 預設啟動兩個本機程序，可用 `--nproc N` 指定數量，或自行用 `torchrun`。MP 固定以一個程序用兩張卡。舊指令仍可用，但 `plan` 只產生新語法。想固定評估一種策略，例如 `./lai plan --parallelism fsdp2 --nproc 2`，放不下時不會換成別的策略。

<a id="plan-before-training"></a>
## 開訓前先用工具看建議

新開全量訓練可先跑 `./lai plan cpt --data data/cpt`。選哪個目標，取決於你想少用 GPU，還是想縮短訓練時間：

- **`--goal fit`（預設）：** 不確定目前設定放不放得下，或想把其他 GPU 留給別的工作，先用這個。同一精度下，有餘裕就用一張，否則考慮分層或 FSDP2。
- **`--goal throughput`：** 若相容 GPU 各自都放得下一份模型，估算時優先考慮 DDP，但 DDP 也必須實際通過短測。同一精度下，其他放得下的配置（串行 MP、流水線 MP、FSDP2）會一起比較，也可能勝出。每個配置用合成資料實跑一次暖身、兩次計時更新，比較所有 GPU 合計的每秒監督 token。與最快結果差距在 5% 內時，優先用通過測試的 DDP；否則偏向較簡單的配置。即使只指定 DDP 或只有 DDP 放得下，也會短測。預設摘要會顯示未選原因，`--details` 可看速度、顯存和失敗細節。

讀取**當下剩餘**顯存前，工具會執行 Python 垃圾回收，並釋出本程序未使用的 PyTorch CUDA 快取。它不會清除仍在用的張量或其他程序的快取；Kaggle 的 `!./lai plan` 子程序也無法清理 Notebook 父 kernel 的 CUDA 快取。未指定視窗從 2048 tokens 開始估，必要時再縮短。你指定的 `--max-length` 和每卡 `--batch-size` 都不會改。工具估算各卡的顯存峰值，納入重算時的中間張量、全長 logits 與反向傳播、最佳化器更新和多卡通訊開銷，並要求每張選用的卡都留有安全餘裕。顯存估算與合成試跑都不保證正式訓練一定成功。試跑不讀你的語料、不下載模型權重、不寫 checkpoint，每個配置分開計時：初始化與暖身預設上限 300 秒，暖身完成後的計時上限 120 秒。可用 `--benchmark-startup-timeout 秒數` 或 `--benchmark-timeout 秒數` 調整。短測會即時顯示階段，進度條只計算完成的更新，不猜編譯進度。要互相比較的配置通過顯存估算就開始短測，不另設主機 RAM 門檻；若實跑回報系統記憶體配置失敗，會與 CUDA 顯存不足分開呈現。加 `--no-benchmark` 可只用顯存估算和規則，不做短測。若指定設定未通過，工具會列出最接近的配置，並在可行時建議縮短視窗或減小 batch 後重新估算；不會自行更改設定，也不會給出未通過估算的訓練指令。直接複製最上方 **Recommended usage** 的指令。加 `--details` 可查看各卡顯存與估算依據；若短測失敗，也會顯示原始錯誤摘要及 Python／Transformers 環境；程式則可讀 `--json` 的 `recommended_usage`。檢查訓練環境用 `./lai doctor`。

用已備好的訓練資料估算每個實測配置的時間：

```bash
./lai plan cpt --data data/cpt --goal throughput --epochs 2 --details
```

工具用實際監督 token 數除以各配置合成短測的每秒 token。CPT 每個下一 token 只計一次（含文件結尾）；SFT 只算答案和結束符，不算提示。若設定 `--max-steps`，會依正式訓練的種子與各配置的全域 batch 計算，所以同樣的更新上限可能處理不同 token 數。沒完成短測的配置不會估時。這是**權重更新時間**的粗估，不含準備、驗證、存檔及上傳。短測預設每次累積 2 個微批次，正式訓練預設 16；要讓兩邊一致可加 `--gradient-accumulation 16`，短測會更久，預設的計時上限也會放寬。真實語料只用於計數，不會拿來跑短測。

預設從固定版 [Qwen3.5-2B 指令模型](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 出發。Lai 內建其文字模型尺寸，可離線規劃；固定版 Base 的尺寸相同，也可離線規劃。其他相容的 Qwen3.5 Hub 模型若沒指定 `--revision`，規劃工具會查預設分支的最新 commit，只讀該版本的模型設定，並把完整 SHA 帶進建議指令。本機目錄不用填版本。工具只給**新開全量 CPT/SFT**的指令，不替舊 checkpoint、TPU 或 adapter 重新選模式。訓練時仍照常執行驗證。

### 優化器怎麼選

指定優化器就固定。用 `--optimizer auto` 時，如果相同配置與卡數放得下，CPT 在原生 BF16 卡上優先考慮 [Muon](https://arxiv.org/abs/2502.16982)，SFT 優先考慮 AdamW；需要省優化器狀態顯存則用 Adafactor。這是選擇原則，不是已測過你的資料哪個訓練品質或速度最好。合成短測只用選定的優化器、精度和視窗比較不同多卡配置。

### 混合精度與 TF32

`./lai plan cpt` 和 `./lai plan sft` 會查選用顯卡的原生 BF16 與 TF32 支援，並把選定值寫進 **Recommended usage**。兩個階段都有原生 BF16 就先用 BF16。像 T4 沒有原生 BF16 時先估 FP32；CPT 若沒有更穩健且放得下的配置，才會建議 FP16，SFT 則需手動選 `--mixed-precision fp16`。即使有 GradScaler，BF16 預訓練模型在 FP16 仍可能溢位。TF32 只影響適用的 FP32 運算，不會縮小權重儲存。要維持 IEEE FP32：

```bash
./lai plan sft --data data/sft --mixed-precision off --tf32 off
```

直接執行 `train` 時，不帶新旗標會沿用原有預設；接訓應保留相同的混合精度與 TF32 設定。

## FSDP2：拆權重、梯度和優化器狀態

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) 會在需要某一層時才聚合該層權重，反傳後把梯度還原成各卡的分片。平時每張卡只保留自己的分片，換來較低的常駐顯存；逐層通訊有成本，不一定比 DDP 或雙卡分層快。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture loopres --data data/cpt --output runs/fsdp2-01 \
  --parallelism fsdp2 --nproc 2 --optimizer adamw
```

- 支援 Dense／LoopRes 全量 CPT、SFT。FSDP2 支援 AdamW（未指定時的預設）、Adafactor、Muon。顯卡都支援原生 BF16 時才用 BF16；不支援時 AdamW／Adafactor 用 FP32，CUDA Muon 則要求每張卡都支援原生 BF16。FSDP2 目前不提供未驗證跨卡 GradScaler 的 FP16 路徑。全量 CPT/SFT 可加[遞迴 MTP](mtp.zh-TW.md)。不能混用 `--parallelism mp` 或 `--time-limit`；可用 `--max-steps` 與 `--save-every` 控制步數和存檔頻率。
- 用 AdamW 時，若顯存仍不夠且主機 RAM 有餘裕，再加 `--fsdp-cpu-offload`。權重分片、梯度和優化器狀態會在主機與 GPU 間搬移，通常較慢。Kaggle T4 ×2 建議先用 `--parallelism mp`。
- 啟動時會顯示模式。看 `run.json` 裡的 `hardware.distribution=fsdp2` 和 `hardware.sharded_parameters_per_rank`，再看 `metrics.jsonl` 的逐卡峰值。完整訓練會產生 `summary.json` 和 `checkpoint.pt`。匯集 checkpoint 也需要主機 RAM 和磁碟。
- 同階段續訓要保留同一版程式、優化器、模式、卡數與 offload 設定。FSDP2 完成的全量 CPT 可用 `--init-full` 交給新的 SFT，只移轉權重。Kaggle notebook 可直接執行 `./lai`；自動產生的 Kaggle 工作尚不會加入 FSDP2 旗標。
