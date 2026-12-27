# 單卡、雙卡分層、DDP 與 FSDP2

[首頁](../../README.zh-TW.md) · [English](multi-gpu.md) · **繁體中文**

[Loop](../reference/dual-loop.zh-TW.md) 讓每個可變長度核心和閘門留在同一張卡，支援專用分階段流水線。用 `kai bench-train` 在同一台機器比較序列 MP；比較兩邊請使用相同的 `--loop-layers N`。


KAI 預設只用第一張可見 GPU。就算環境看得到兩張或更多，也不會自動拆模型或開啟 DDP。用 `CUDA_VISIBLE_DEVICES` 挑卡，用下列參數選訓練模式。

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | 不加多卡旗標，預設單卡。 |
| 單張卡放不下 | 用 `--parallelism mp` 將一份模型按連續層切到多張 GPU。 |
| 每張卡都放得下，想提高吞吐 | `--parallelism ddp` 可搭配 `--nproc N`。DDP 讓每張卡各有一份完整模型，各自處理部分資料再同步梯度，不合併顯存。 |

```bash
# 用兩卡顯存放一份完整模型
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --parallelism mp

```

### 多卡分層與流水線

全量 CUDA CPT／SFT 可用 `--parallelism mp-pipeline`。每張卡負責一段連續層，第一張卡保留詞嵌入、最後的正規化和輸出頭。流水線同時保留的微批數上限取卡數與梯度累積次數的較小值。請設定 `--gradient-accumulation` 至少為 2。Token batching、MTP、PLE、ESC 和 Block AttnRes 使用串行 MP。

直接執行 MP 時，預設使用可見 GPU，最多每個可獨立放置的層組一張卡。可用 `--mp-size N` 限定張數。Plan 會考慮顯存、每卡 SM 數和 GPU 間的直接存取能力，再比較可行配置的吞吐量。保留建議指令的 `CUDA_VISIBLE_DEVICES` 順序和 `--mp-cuts`。例如 `--mp-cuts 6,14` 會在第 6、14 層之前切分，層號從 0 起算。

```bash
./kai plan cpt --data data/cpt --optimizer mix --goal throughput
./kai verify cpt --focus mp --optimizer mix --mp-size 3 --mp-cuts 6,14

# 用兩份模型分攤資料，提高吞吐
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --parallelism ddp --nproc 2 --gradient-accumulation 8
```

- 分層和 DDP 不能同時用。Loop 的兩個可變長度核心各自留在同一張卡，切分點在核心以外。自行用 `torchrun --standalone --nproc-per-node=2 ./kai train cpt --parallelism ddp …` 時不加 `--nproc`；若另指定 Hub 版本，請傳完整 commit SHA。
- DDP 的每次更新批次是卡數 × 每卡 batch × 累積步數。上面用 2 卡各累積 8 次，對齊單卡累積 16 次。
- 在 `run.json` 中，指定切點的分層使用 `cuda-layer-split-v2`，保存卡數與切點。續跑會沿用配置，也能讀取舊的雙卡 v1。DDP 記錄 `hardware.backend=nccl` 和 `signature.world_size`。`metrics.jsonl` 有每卡峰值；只有 rank 0 存 checkpoint。要精確續跑，保留原本的訓練模式和卡數。


`train` 不指定 `--parallelism` 時用單張卡。可選 `ddp`、`fsdp2`、`mp`（串行）或 `mp-pipeline`（流水線）。DDP／FSDP2 預設啟動兩個本機程序，可用 `--nproc N` 指定數量，或自行用 `torchrun`。MP 使用單一程序和至少兩張 GPU。舊指令仍可用，但 `plan` 只產生新語法。想固定評估一種策略，例如 `./kai plan --parallelism fsdp2 --nproc 2`，放不下時不會換成別的策略。

<a id="plan-before-training"></a>
## 開訓前先用工具看建議

新開全量訓練可先跑 `./kai plan cpt --data data/cpt`。選哪個目標，取決於你想少用 GPU，還是想縮短訓練時間：

- **`--goal auto`（預設）** 偵測到準備好的 `train.jsonl` 且啟用測速就使用 throughput，其餘使用 fit。
- **`--goal fit`** 不確定目前設定放不放得下，或想把其他 GPU 留給別的工作，先用這個。同一精度下，有餘裕就用一張，否則考慮分層或 FSDP2。
- **`--goal throughput`** 會分別估算單卡、DDP、串行 MP、流水線 MP 和 FSDP2 在 standard CE 與分塊 CE 下的顯存。預設嘗試 128、256、512、1024、2048 個目標位置，略過不需分塊的重複測試。完整投影放不下的 DDP 仍可用分塊 CE 參加。指定 `--logit-chunk-size 512` 可只測該大小；加上 `--compare-fused` 會在已安裝選用相依套件時，把實驗性 Liger fused CE 加入相同的合成短測。

搜尋範圍大時，Plan 先為各配置挑出可容納的最大 CE 分塊，保留每個可行的卡數。入選組合在相同精度與最佳化器下用合成資料暖身一次、計時兩次，依所有卡合計的監督 token/s 排序。每種配置先挑最快的 CE。配置之間若與最快結果相差 5% 以內，優先選 DDP，再偏好較簡單的配置。終端表格以星號標出建議組合。短測失敗的組合不會被推薦。

以雙卡、每卡 batch 1 且 DDP 可用為例，預設短測每次更新共 4 筆，正式訓練共 16 筆。雙卡 DDP 正式訓練每張卡累積 8 次，單卡或 MP 則累積 16 次。一般情況下，正式訓練的全域 batch 從每卡 batch 的 16 倍起算，向上調至可由指定或可見卡數均分。想讓短測與正式訓練每次都處理相同的總樣本數，可指定 `--global-batch-size 16`。手動指定 `--gradient-accumulation` 則固定每個 rank 的累積次數，各配置的全域 batch 可能不同。

讀取**當下剩餘**顯存前，工具會執行 Python 垃圾回收，並釋出本程序未使用的 PyTorch CUDA 快取。它不會清除仍在用的張量或其他程序的快取。未指定視窗從 2048 tokens 開始估，必要時再縮短。你指定的 `--max-length` 和每卡 `--batch-size` 都不會改。工具估算各卡的顯存峰值，納入重算時的中間張量、所選 CE 的 logits 與反向傳播、最佳化器更新和多卡通訊開銷，並要求每張選用的卡都留有安全餘裕。顯存估算與合成試跑都不保證正式訓練一定成功。試跑不讀你的語料、不下載模型權重、不寫 checkpoint，每個配置分開計時：初始化與暖身預設上限 300 秒，暖身完成後的計時上限從 120 秒起，依微批數調整。可用 `--benchmark-startup-timeout 秒數` 或 `--benchmark-timeout 秒數` 調整。短測會即時顯示階段，進度條只計算完成的更新，不猜編譯進度。要互相比較的配置通過顯存估算就開始短測，不另設主機 RAM 門檻；若實跑回報系統記憶體配置失敗，會與 CUDA 顯存不足分開呈現。加 `--no-benchmark` 可只用顯存估算和規則，不做短測。若指定設定未通過，工具會列出最接近的配置，並在可行時建議縮短視窗或減小 batch 後重新估算；不會自行更改設定，也不會給出未通過估算的訓練指令。直接複製最上方 **Recommended usage** 的指令。加 `--details` 可查看各卡顯存與估算依據；若短測失敗，也會顯示原始錯誤摘要及 Python／Transformers 環境；程式則可讀 `--json` 的 `recommended_usage`。檢查訓練環境用 `./kai doctor`。

用已備好的訓練資料估算每個實測配置的時間：

```bash
./kai plan cpt --data data/cpt --goal throughput --epochs 2 --details
./kai doctor --check-ce --loss-backend fused
./kai plan cpt --data data/cpt --goal throughput --compare-fused --json plan.json
```

`doctor --check-ce` 會驗證原生 CE 的 loss／梯度一致性，並回報 Liger 是否能在每張可見 GPU 上執行。`--compare-fused` 會把選用核心加入規劃器的真實合成更新；失敗的 fused 短測不會獲選，建議指令也會帶入實測選出的 CE 參數。

工具用實際監督 token 數除以各配置合成短測的每秒 token。CPT 每個下一 token 只計一次（含文件結尾）；SFT 只算答案和結束符，不算提示。若設定 `--max-steps`，會依正式訓練的種子與各配置的全域 batch 計算，所以同樣的更新上限可能處理不同 token 數。沒完成短測的配置不會估時。這是**權重更新時間**的粗估，不含準備、驗證、存檔及上傳。使用 `fit` 時，每個 rank 預設短測累積 2 次，正式訓練累積 16 次。真實語料只用於計數，不會拿來跑短測。

預設從固定版 [Qwen3.5-2B 指令模型](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 出發。KAI 內建其文字模型尺寸，可離線規劃；固定版 Base 的尺寸相同，也可離線規劃。其他相容的 Qwen3.5 Hub 模型若沒指定 `--revision`，規劃工具會查預設分支的最新 commit，只讀該版本的模型設定，並把完整 SHA 帶進建議指令。本機目錄不用填版本。工具只給**新開全量 CPT/SFT**的指令，不替舊 checkpoint 或 TPU 重新選模式。訓練時仍照常執行驗證。

### 優化器怎麼選

指定優化器就固定。用 `--optimizer auto` 時，如果相同配置與卡數放得下，CPT 在原生 BF16 卡上優先考慮 [Muon](https://arxiv.org/abs/2502.16982)，SFT 優先考慮 AdamW；需要省優化器狀態顯存則用 Adafactor。這是選擇原則，不是已測過你的資料哪個訓練品質或速度最好。合成短測只用選定的優化器、精度和視窗比較不同多卡配置。

### 混合精度與 TF32

`./kai plan cpt` 和 `./kai plan sft` 會查選用顯卡的原生 BF16 與 TF32 支援，並把選定值寫進 **Recommended usage**。兩個階段都有原生 BF16 就先用 BF16。像 T4 沒有原生 BF16 時先估 FP32；CPT 若沒有更穩健且放得下的配置，才會建議 FP16，SFT 則需手動選 `--mixed-precision fp16`。即使有 GradScaler，BF16 預訓練模型在 FP16 仍可能溢位。TF32 只影響適用的 FP32 運算，不會縮小權重儲存。要維持 IEEE FP32：

```bash
./kai plan sft --data data/sft --mixed-precision off --tf32 off
```

直接執行 `train` 時，不帶新旗標會沿用原有預設；接訓應保留相同的混合精度與 TF32 設定。

## FSDP2：拆權重、梯度和優化器狀態

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) 會在需要某一層時才聚合該層權重，反傳後把梯度還原成各卡的分片。平時每張卡只保留自己的分片，換來較低的常駐顯存；逐層通訊有成本，不一定比 DDP 或雙卡分層快。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --loop --data data/cpt --output runs/fsdp2-01 \
  --parallelism fsdp2 --nproc 2 --optimizer adamw
```

- 支援 Dense／Loop 全量 CPT、SFT。FSDP2 支援 AdamW（未指定時的預設）、Adafactor、Muon、Lion 和 Mix。顯卡都支援原生 BF16 時，模型才預設用 BF16；否則預設用 FP32。只要有一張卡不支援原生 BF16，Muon 的正交化也會自動改用 FP32。FSDP2 目前不提供未驗證跨卡 GradScaler 的 FP16 路徑。全量 CPT/SFT 可加[遞迴 MTP](../reference/mtp.zh-TW.md)。不能混用 `--parallelism mp`；已支援 `--time-limit`：所有 rank 一起匯集分片 checkpoint，並等到 rank 0 完成寫入與上傳，再接收同步的上傳結果。若 checkpoint 集體通訊失敗，會關閉分散式程序群組，讓其他 rank 一起失敗而不是卡住；每個 rank 也會在輸出目錄寫下 `pause-failure-<start>-<step>-rank-<rank>.json`，讓所有 rank 的錯誤都包含原始例外。仍可用 `--save-every` 與 `--max-steps` 控制存檔頻率與訓練長度。
- 用 AdamW 時，若顯存仍不夠且主機 RAM 有餘裕，再加 `--fsdp-cpu-offload`。權重分片、梯度和優化器狀態會在主機與 GPU 間搬移，通常較慢。
- 啟動時會顯示模式。看 `run.json` 裡的 `hardware.distribution=fsdp2` 和 `hardware.sharded_parameters_per_rank`，再看 `metrics.jsonl` 的逐卡峰值。完整訓練會產生 `summary.json` 和 `checkpoint.pt`。匯集 checkpoint 也需要主機 RAM 和磁碟。
- 同階段續訓要保留同一版程式、優化器、模式、卡數與 offload 設定。FSDP2 完成的全量 CPT 可用 `--init-full` 交給新的 SFT，只移轉權重。
