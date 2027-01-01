# 單卡、多卡分層、DDP、FSDP2 與長序列切分

[首頁](../../README.zh-TW.md) · [English](multi-gpu.md) · **繁體中文**

[Loop](../reference/dual-loop.zh-TW.md) 讓每個可變長度核心和閘門留在同一張卡，支援專用分階段流水線。用 `kai bench-train` 在同一台機器比較序列 MP；比較兩邊請使用相同的 `--loop-layers N`。


KAI 預設只用第一張可見 GPU。就算環境看得到兩張或更多，也不會自動拆模型或開啟 DDP。用 `CUDA_VISIBLE_DEVICES` 挑卡，用下列參數選訓練模式。

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | 不加多卡旗標，預設單卡。 |
| 單張卡放不下 | 用 `--parallelism mp` 將一份模型按連續層切到多張 GPU。 |
| 每張卡都放得下，想提高吞吐 | `--parallelism ddp` 可搭配 `--nproc N`。DDP 讓每張卡各有一份完整模型，各自處理部分資料再同步梯度，不合併顯存。 |
| 單條長序列占用太多顯存 | Dense CPT 可試 `--parallelism cp` 切分序列，或 `cp-fsdp2` 同時分片模型狀態。 |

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

先執行 `./kai plan cpt --data data/cpt --optimizer mix`。指定的最佳化器、視窗和手動設定會固定。準備好資料時，Plan 會從實際長度抽樣，訓練測速使用隨機權重和 token ID。沒有資料時用固定長度的合成樣本。

- **`--goal auto`（預設）** 啟用測速時選 throughput，加上 `--no-benchmark` 則選 fit。
- **`--goal fit`** 不確定目前設定放不放得下，或想把其他 GPU 留給別的工作，先用這個。同一精度下，有餘裕就用一張，否則考慮分層或 FSDP2。
- **`--goal throughput`** 以所有卡合計的每秒監督 token 數比較實測組合。終端用星號標出推薦項。

1. **估算**。先算單卡、DDP、FSDP2、MP 和流水線 MP 的逐卡顯存與安全餘裕。依層的計算分布、流水線成本、GPU 間直接存取、padding 和可容納的微批安排測速順序。standard CE 放不下時，優先試可行的大分塊，保留小分塊應付實際 OOM。未固定 CE 時，CPT 會自動納入已安裝的 Liger，限 BF16／FP32。
2. **短測**。預設快速搜尋以隔離程序先暖身一次、計時兩次。共同樣本以約 4,096 個 token 位置為目標，依合法微批、卡數、流水線需求與手動指定的工作量調整，保留樣本中最長的序列。實測有競爭力的策略後，只逐步探查鄰近的合法批次，不直接跳到估算最大容量；明顯落後或缺乏安全顯存餘裕的選擇先延後。失敗組合不會勝出，未成功時仍繼續其他硬體策略與省顯存備援。短測通過不代表所有大批次都已實測。
3. **複測**。快速搜尋只用相同工作量重新確認暫定推薦，不讀測速快取；若它失敗或實測失去優勢，才複測新的領先者。速度差落在至少 5% 及實測波動範圍內時，優先採用顯存餘裕較安全且有確認依據的結果，不因極小的名目加速換配置。自動執行優化先測一項，有穩定收益才續測（不同 FP8 能力或明確要求例外）。完整搜尋才保留反向複測兩位決選者、完整更新與較廣的執行比較。納入暖機成本，不預設哪一種平行模式較快。

**保守延後候選。** 在設備、精度、CE、固定工作量及可行重算選項相同，且 DDP 有額外顯存餘裕時，若 FSDP2 或串行 MP 未開啟新的容量或 kernel 選項，可先保留作備援。CP 與 CP-FSDP2 也依相同條件比較。等效設備配置、無新效益的較小 CE 分塊，以及沒有 padding 改善或獨立 kernel 的重複分組也可延後。不同設備能力、真正流水線重疊、序列分割、較大可行微批與省顯存組合仍保留。若優先配置實測失敗、超出顯存餘裕，或不比相同工作量的單卡快，備援可在原本總預算內恢復實測。已實測無重算且有足夠餘裕時，額外單獨重算或 offload 先保留供顯存救援，不重複測完全相同配置。手動指定布局優先。報告列出延後、恢復的數量與原因；**未測備援不代表已證實比較慢**。

串行 MP 的 activation offload 不會憑估算扣除顯存。僅在原估算接近可行、符合選定的單 process pinned memory cap，且持久狀態、安全餘裕與主機 RAM 足夠時安排實機探測；必須有正式計時階段的實際搬移量及安全 GPU 尖峰顯存才可推薦。

完整搜尋中，若 CPT 前兩名正式全域批次相同、短測樣本偏少且速度接近，Plan 會估算兩組都跑完整更新的成本。較慢者達到領先者 85% 即可考慮，包含流水線時放寬到 75%。預算足夠才用同一批資料各計時 2 或 3 次，結果列在 `Full update`。短測和完整更新分開統計。若再測一次單卡、串行 MP 或已測配置的較大微批就會擠掉完整複測，Plan 會優先保留決選時間。預算不足時顯示估計需求和剩餘秒數。若只完成一組，仍以可比較的結果排序。需要強制每次都測正式批次可用 `--global-batch-size 16`。

跨卡通訊成本高時，單卡可能更快。Plan 可用單卡作為對照，在工作量相同時顯示最佳多卡實測相對於單卡的吞吐量差距。預算緊時，前兩名的複測可能優先於單卡對照。

CPT 以吞吐量為目標且自動選 CE 分塊時，若某個配置連 128 列都放不下，Plan 會依序估算 64、32 列，找到能保留安全餘裕的尺寸就停止。通過訓練實測才會推薦該尺寸。可用 `--logit-chunk-size N` 固定分塊。

每次更新的預設全域筆數從 16 乘上起始微批大小開始，將 16 向上調整為卡數的倍數。短測可用較少筆數。指定 `--global-batch-size 16` 可讓測速和正式訓練都以 16 筆為目標。指定 `--gradient-accumulation` 會鎖定每卡微批數，各配置的全域筆數可能不同。

**預設 `--search quick`**：優先取得可安全執行的實測建議。以短共同樣本避免每個 worker 都跑最大訓練更新，保留最長樣本。若已實測領先的策略有安全可行、但被短樣本排除的鄰近批次，最多放大一次共同樣本（最多兩倍列數），只讓原領先者與該批次再次同量對照。共通的啟動／資源失敗不應反覆測每種等效設定。可信但雜訊大的競爭者最多加一次同量複測，不把大幅速度差距當平手。若短測只有一個 microbatch，且正式累積可採 FSDP 通訊／H2D 重疊，改以兩個 microbatch 複測控制組再比較累積相關優化。固定批次只對最終選定設定驗證實際完整更新（一次暖機與一次計時；已完成同等更新則不重測，過大的額外工作可延後並標示），不把不同工作量的速度混在一起排名。實測完整更新失敗會淘汰該設定，最多再驗證一個替代方案。預設延後較大未測批次、全套編譯與 checkpoint I/O 掃描；明確加 `--compile auto` 可測編譯，`--global-batch-size N` 可固定所有對照的更新大小。沒有預設總時間上限，可用 `--budget-seconds` 指定；報告明示未驗證、延後與外推結果，不宣稱全域最佳。

**`--search thorough`** 保留較廣的分層搜尋。Plan 先針對每種實際不同的 GPU 組合與平行策略，選擇最多兩組代表配置初測。容量階段以有界方式保留最大可行固定批次、一組有效 packing 與不同的省顯存／核心路徑；接著實測領先策略最多追加四組細部配置，次領先策略最多追加兩組。基本配置失敗時先嘗試顯存較安全或不同機制的備援，成功後才重新開啟一次容量階段。實測 OOM 後延後同一顯存路徑且批次／分塊不更小的配置。每種策略最多再恢復三組備援；明確要求的 CE 比較可各追加一組獨立試驗。這些是候選數上限，不是總時間限制。報告分開顯示估算／保留組合、各階段預定及實際嘗試數、未量測的延後候選。使用者明確指定的布局或執行選項不會被替換；推薦結果是已完成實測的最佳方案，不宣稱全域最佳。

Plan **預設沒有總時間上限**。只有需要限制所有測速程序（包含啟動、暖身、重試、複測和編譯）時，才明確指定 `--budget-seconds 600`。前置的模型設定讀取、資料長度統計和結束清理另計。有限候選、保守延後與有界細部搜尋仍會執行；當測速失敗且尚無成功組合時，優先嘗試其他未測的可行布局，而不是反覆卡在同一策略。每組程序保留無實際進度的保護：啟動與暖身預設 900 秒，測速從 120 秒起，依微批數調整。可用 `--benchmark-startup-timeout` 和 `--benchmark-timeout` 調整。自動 GDN 探測預設沒有獨立硬時限，只有明確指定 `--gdn-probe-seconds N` 才限制秒數。Autotuner 候選有實際進展才會延長無進度保護，單純的 CPU／堆疊心跳不會。如果在首次成功量測前確實探測逾時、且總預算尚未耗盡，Plan 會明示改用 PyTorch GDN 並固定在建議指令。指定 `--require-gdn-kernels` 會禁止此備援。

`--details` 會顯示排除原因、每張卡的顯存需求和複測結果。`--json` 可讀取 `ce_candidates`、`benchmark.search`、`benchmark.finalists` 和 `recommended_usage`。建議只代表本機、此工作負載和時間預算內的測量。實際訓練仍可能受資料讀取、同機工作或更長樣本影響。

用已備好的訓練資料估算每個實測配置的時間：

```bash
./kai plan cpt --data data/cpt --goal throughput --epochs 2 --details
./kai doctor --check-ce --loss-backend fused
./kai plan cpt --data data/cpt --goal throughput --compare-fused --json
```

`doctor --check-ce` 會驗證原生 CE 的 loss／梯度一致性，並回報 Liger 是否能在每張可見 GPU 上執行。可用 `--no-compare-fused` 關閉額外比較。失敗的 fused 短測不會獲選，建議指令也會帶入實測選出的 CE 參數。

工具用實際監督 token 數除以各配置合成短測的每秒 token。CPT 每個下一 token 只計一次（含文件結尾）；SFT 只算答案和結束符，不算提示。若設定 `--max-steps`，會依正式訓練的種子與各配置的全域 batch 計算，所以同樣的更新上限可能處理不同 token 數。沒完成短測的配置不會估時。這是**權重更新時間**的粗估，不含準備、驗證、存檔及上傳。使用 `fit` 時，每個 rank 預設短測累積 2 次，正式訓練累積 16 次。真實語料只用於計數，不會拿來跑短測。

預設從固定版 [Qwen3.5-0.8B 指令模型](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 出發。KAI 內建其文字模型尺寸，可離線規劃；固定版 Base 的尺寸相同，也可離線規劃。其他相容的 Qwen3.5 Hub 模型若沒指定 `--revision`，規劃工具會查預設分支的最新 commit，只讀該版本的模型設定，並把完整 SHA 帶進建議指令。本機目錄不用填版本。工具只給**新開全量 CPT/SFT**的指令，不替舊 checkpoint 或 TPU 重新選模式。訓練時仍照常執行驗證。

### 優化器怎麼選

指定優化器就固定。用 `--optimizer auto` 時，如果相同配置與卡數放得下，CPT 在原生 BF16 卡上優先考慮 [Muon](https://arxiv.org/abs/2502.16982)，SFT 優先考慮 AdamW；需要省優化器狀態顯存則用 Adafactor。這是選擇原則，不是已測過你的資料哪個訓練品質或速度最好。合成短測只用選定的優化器、精度和視窗比較不同多卡配置。

### 混合精度與 TF32

`./kai plan cpt` 和 `./kai plan sft` 會查選用顯卡的原生 BF16 與 TF32 支援，並把選定值寫進 **Recommended usage**。兩個階段都有原生 BF16 就先用 BF16。像 T4 沒有原生 BF16 時先估 FP32；CPT 若沒有更穩健且放得下的配置，才會建議 FP16，SFT 則需手動選 `--mixed-precision fp16`。即使有 GradScaler，BF16 預訓練模型在 FP16 仍可能溢位。TF32 只影響適用的 FP32 運算，不會縮小權重儲存。要維持 IEEE FP32：

```bash
./kai plan sft --data data/sft --mixed-precision off --tf32 off
```

直接執行 `train` 時，不帶新旗標會沿用原有預設；接訓應保留相同的混合精度與 TF32 設定。

## 長序列 CPT

`cp` 讓同機的所有 rank 合作處理同一批資料。各 rank 只保留部分 token，注意力和 GDN 在運算前交換資料，讓每組 head 看到整段序列，再將輸出送回各 rank。CE 只投影當地的目標，以全域有效 token 數正規化。即使是兩張卡，`--batch-size 1 --gradient-accumulation 4` 仍是每次更新四筆。`cp-fsdp2` 額外分片參數、梯度和優化器狀態。

適用於固定批次的 Dense Qwen3.5 CPT，使用預設 RoPE、零注意力 dropout 和內建驗證。Q、線性 K 與線性 V 的 head 數要能被程序數整除。不能一起用打包、PLE、MTP、LastKV、FP8 或編譯。CP 搭配 FSDP2 限 FP32 或 BF16，停用 CPU 卸載。續跑時保持相同模式與程序數。

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --data data/cpt --optimizer mix --max-length 4096
./kai verify cpt --focus cp-fsdp2 --nproc 2 --max-length 4096 --optimizer mix
```

Plan 自動搜尋從 4096 tokens 起考慮符合條件的切分。較短序列也能明確指定模式。每層都要跨卡交換資料，先看[同工作量的實測](verify.zh-TW.md)再決定。

## FSDP2：拆權重、梯度和優化器狀態

`--fsdp-policy full` 是直接訓練的預設。選 `keep` 會保留前向收集的完整權重供反傳使用，選 `accumulate` 會把梯度同步延到最後一個微批。`keep-accumulate` 同時啟用兩者。後三種會增加顯存需求。CPU offload 只支援 `full`。續跑會繼承原設定，舊檔視為 `full`。Plan 只對入選的 FSDP2 配置測可行變體，指定策略時就固定。

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) 會在需要某一層時才聚合該層權重，反傳後把梯度還原成各卡的分片。平時每張卡只保留自己的分片，換來較低的常駐顯存；逐層通訊有成本，不一定比 DDP 或雙卡分層快。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --loop --data data/cpt --output runs/fsdp2-01 \
  --parallelism fsdp2 --nproc 2 --optimizer adamw
```

- 支援 Dense／Loop 全量 CPT、SFT。FSDP2 支援 AdamW（未指定時的預設）、Adafactor、Muon、Lion 和 Mix。顯卡都支援原生 BF16 時，模型才預設用 BF16；否則預設用 FP32。只要有一張卡不支援原生 BF16，Muon 的正交化也會自動改用 FP32。FSDP2 目前不提供未驗證跨卡 GradScaler 的 FP16 路徑。全量 CPT/SFT 可加[遞迴 MTP](../reference/mtp.zh-TW.md)。不能混用 `--parallelism mp`；已支援保險計時 `--checkpoint-after`／`--time-limit` 與明確安全停訓 `--stop-after`：所有 rank 一起匯集分片 checkpoint，並等到 rank 0 完成寫入與上傳，再接收同步的上傳結果。保險計時完成後繼續訓練。若 checkpoint 集體通訊失敗，會關閉分散式程序群組，讓其他 rank 一起失敗而不是卡住；每個 rank 也會在輸出目錄寫下 `pause-failure-<start>-<step>-rank-<rank>.json`，讓所有 rank 的錯誤都包含原始例外。仍可用 `--save-every` 與 `--max-steps` 控制存檔頻率與訓練長度。
- 用 AdamW 時，若顯存仍不夠且主機 RAM 有餘裕，再加 `--fsdp-cpu-offload`。權重分片、梯度和優化器狀態會在主機與 GPU 間搬移，通常較慢。
- 啟動時會顯示模式。看 `run.json` 裡的 `hardware.distribution=fsdp2` 和 `hardware.sharded_parameters_per_rank`，再看 `metrics.jsonl` 的逐卡峰值。完整訓練會產生 `summary.json` 和 `checkpoint.pt`。匯集 checkpoint 也需要主機 RAM 和磁碟。
- 同階段續訓要保留同一版程式、優化器、模式、卡數與 offload 設定。FSDP2 完成的全量 CPT 可用 `--init-full` 交給新的 SFT，只移轉權重。
