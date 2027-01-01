# KAI 命令參考

[首頁](../../README.zh-TW.md) · [English](cli-reference.md) · **繁體中文**

下表整理常用選項。完整旗標與當前預設值可用 `./kai --help`、`./kai chat --help`、`./kai plan --help` 或 `./kai train cpt --help` 查看。

<a id="verify"></a>
## GPU 消融實驗 `./kai verify`

直接執行 `./kai verify cpt` 預設在完整 KAI、`mix` 和自動估算的各群組分卡上，使用代表性變長樣本、暖機一次，以及自適應 2–3 次計時更新，自動嘗試相容的執行優化群組。共用對照跑滿三次；明顯相近／較慢的候選初測兩次即停，標為初步 SCREEN，不代表已確認無收益；可能有收益或不確定則在同一 worker 補跑第三次。`--repeats N` 恢復完整固定次數與原預設工作量；`--examples N` 保留指定樣本數。用 `--dense` 測原始模型或自行指定架構開關，仍會自動測試且固定原架構。預設群組是 `ce checkpoint transfer kernels packing compile`。獨立 DDP／FSDP2／MP／CP 多卡策略消融預設不跑，由 Plan 選擇多卡布局；需要時再指定 `--checks parallel` 或對應的 `--focus`。其他群組仍可在單卡放不下時使用多卡布局。覆蓋率分別列出數值匹配、FP8 偏差量測、不相容、其他布局待測和時間不足的項目。預算不足不算完成。Plan 和 Train 只開啟自行指定的架構功能，單項 `--focus` 也須指定 `--kai` 才套用整組架構。最終效益摘要（JSON 的 `benefit_diagnostics`）區分正確性通過與實際速度／顯存收益，指出實測退步、沒有明顯收益、正常取捨、初測不確定及未驗證項目；只分析原本的 matched control，不新增測量，也不把退步直接定性為程式錯誤。

只重測需要修正的細項時，用 `./kai verify cpt --trials streamed compile-block offload-no-recompute`；也可用 `--skip-trials NAME ...` 略過已確認的細項。先執行 `./kai verify --list-trials` 列出精確名稱及依賴（不需 GPU）。兩種選擇方式互斥，可搭配 `--checks` 限制群組。必要的同 lane 對照會自動納入；主動略過不是不相容或已驗證。JSON `trial_selection` 保存範圍，明確指定的細項未取得有效對照時不算成功。Notebook 的 `%kai` 同樣支援。 只有 `--trials` 而無 `--checks` 時會平衡合併相容的單卡群組，以免多卡階段造成額外基準；明確 `--checks` 保留群組順序。各 lane 顯示實際樣本、長度、token 與既有 setup／warmup／timed／phase 耗時。SCREEN 用相同計時前綴比較，微小或不穩定的 compile 差異不外推回本。

自動布局偵測到多張 CUDA GPU、且有多個驗證群組時，會依每組的顯存估算及核心相容性，把可單卡執行的獨立群組分派到不同 GPU 同時測量。每條測試路徑在同一卡、同精度及同工作量上測自己的對照組，不拿異質卡的結果算加速。需要多卡的群組（包含明確指定的 `parallel`）會單獨安排階段，等其他測試結束釋放 GPU 再啟動。明確指定 `--parallelism single|ddp|fsdp2|mp|mp-pipeline` 或單項 `--focus` 時，仍沿用指定布局。報告會標示各路徑的 GPU、精度、長度及本地對照。並行短測仍會共用 CPU、I/O，重要的效能結論建議再單獨複測。

完整 Verify 訓練比較從 4096 tokens 開始（必要時縮短合成工作量），專項合成診斷保留各自的測試長度。Verify 預設沒有總時間上限，會嘗試所有相容的選定比較。只有需要限制整場（含程序啟動、編譯與暖機）時才加 `--budget-seconds N`。`--timeout N` 是獨立的無進度保護（預設 900 秒），有實際進度的程序不受固定單組總時長限制。選填 `--json FILE` 保存量測。用 `--focus ce` 測單卡與 DDP 的一般及分塊 CE，`--focus long-ce` 測單卡一條完整合成序列（預設 2048），`--focus packing` 測單卡分組與原生核心。各組比較相同工作量的訓練更新，並核對首步 loss 與梯度。詳見[消融驗證實驗](../guides/verify.zh-TW.md)。

CPT 和 SFT 的計畫、驗證與訓練都能使用 `--kai`。例如 `./kai verify cpt --kai --focus combo --optimizer mix --repeats 3` 會保留完整架構和 LastKV，逐項驗證執行設定。只有 `--kai --focus lastkv` 會關閉對照組的 LastKV。

### 區分模型架構與執行優化

- **執行優化：** `./kai verify cpt --kai --json verify.json` 固定完整架構、初始權重和工作量，逐項比較訓練技術，核對 loss／梯度、顯存峰值及吞吐量。先看 `coverage`；跳過或未完成的對照不能證明有效。
- **模型架構：** `bench-train` 兩組載入相同版本的模型，以相同種子、合成樣本、更新次數實測成本。對照組不加任何模型開關即為 Dense，`--kai` 與 `train cpt --kai` 使用同一套完整架構（包含 LastKV）。要重現結果可指定同一模型 SHA 或本機權重快照：

```bash
./kai bench-train --model Qwen/Qwen3.5-0.8B --stage cpt --kai \
  --max-length 1024 --optimizer mix --mixed-precision auto --gdn-kernels off \
  --gradient-accumulation 2 --warmup 1 --repeats 3 --json architecture.json
```

將 `--kai` 換成單項架構旗標即可與 Dense 比較。 只有一組啟用 MTP 時，兩組的預設 NTP 投影分塊均固定為 128；明確指定 baseline CE 設定則可另行比較。若要從完整 KAI 中逐項消融，使用 `--baseline-*` 在對照組保留其他功能，包括 `--baseline-ple`、`--baseline-mtp`、`--baseline-lastkv-chunk-size 256`。Loop LoRA 仍須搭配各組的 Loop 旗標。串行 MP 可加上 `--parallelism mp --mp-cuts N`（多切點用逗號分隔），沿用兩組都放得下的相同切點、GPU 和精度。JSON 的 `same_placement`、`same_gdn_backend` 或 `same_execution_settings` 若為 false，效能差異便同時受到分卡、核心或執行設定變動影響。`--gdn-kernels off` 固定參考路徑；若需測原生 GDN，可改用 `--require-gdn-kernels` 要求兩組都通過原生核心檢查。LastKV 建議輸入至少跨三個區塊，才會讀取較早的共用歷史。

兩個工具都是合成資料短測，**不代表模型品質改善**。要判定架構有沒有學得更好，另以相同底模版本、訓練資料切分、種子、監督 token 預算、優化器／學習率策略及資料順序分別跑 Dense 與候選 CPT；再用同一份保留資料評估（例如 `./kai evaluate --checkpoint PATH --validation-config FILE --mode full`）。比較下一 token 的驗證 loss／困惑度及能力保留，不比較含 MTP 的訓練總 loss。固定 token 數時也記錄 GPU 時間；等算力是另一項對照。

用 `--focus combo` 做[整套設定逐項消融](../guides/verify.zh-TW.md#整套設定逐項消融)。預設啟用 chunked CE 和隔層重算。等長合成樣本在 CUDA 上會先估算每組需要的顯存，整場固定分卡與長度。指定 `--parallelism` 可鎖定分卡方式。只有未指定分卡和 `--max-length` 時才會自動縮短合成樣本。需要只測部分項目時，加上 `--ablate checkpoint ce`。速度與顯存欄的正數都代表啟用該項有利。

用 `./kai verify cpt --focus lastkv --lastkv-chunk-size 256` 分別比較 [LastKV](architecture-lab.zh-TW.md#lastkv) 的訓練速度、峰值顯存和評估時的 KV 用量。兩種架構各自檢查梯度，允許 loss 不同。

執行 `./kai verify --focus gdn` 可用兩個獨立程序診斷原生 GDN 啟動、Triton 調校與快取，無須建立訓練權重。 用 `--focus packed-gdn` 直接比較分段與原生變長 GDN 訓練，並查看逐層檢查與調校進度。

可用 `--gdn-kernels off` 固定採用 PyTorch GDN，或用 `--gdn-probe-seconds N` 調整探測預算。

Plan 與訓練支援 `--varlen-attention`、`--varlen-gdn`，可選 `auto`、`native` 或 `segmented`。Plan 可加 `--benchmark-cache DIR`。訓練可加 `--prefetch-depth N` 與 `--profile summary`。

用 `./kai verify cpt --checks compile --kai --parallelism single` 獨立比較 eager、MLP 與 block，或指定 `--focus compile --kai --compile mlp|block` 測單一範圍。Qwen3.5 Dense 解碼器的 `mlp` 編譯共用的純張量 SwiGLU 區域，包括 Loop 第二次訪問的低秩投影；`block` 另外編譯解碼層 RMSNorm 和 Gated Residual 寫回。LastKV/Loop 調度、原生 Attention/GDN、PLE、MTP、loss 和 optimizer 保持 eager。Liger/FP8 自訂核心不會被偷換；沒有可編譯區域時會明確拒絕。驗證資料仍用 eager。

分別指定 `--synthetic-shapes fixed`、`--synthetic-shapes mixed`，或用 `--data DIR` 取樣真實資料長度。每次 update 重複相同的一組樣本。`--warmup-updates N` 為所有對照組設定相同的不計時完整更新次數（預設 1、範圍 1–10），另列暖機和回本時間。報告區分實體 shape、編譯圖數、guard failure、graph break 與實際執行編譯區域的次數／目標數，不把它當成全模型 FLOPs 覆蓋率。計時中出現新圖、或預定純張量區域未完整執行，該測量無效。小幅速度差需獨立複測，正式訓練遇到新資料形狀仍可能重編譯。

CPT、SFT 和 QAT 的 `train` 在 CPU 或 CUDA 可用 `--compile off|mlp|block`，預設關閉。續跑時要繼續編譯就再帶一次旗標。不同模式可互讀權重與優化器狀態，浮點結果可能有微小差異。

`plan --goal throughput` 預設採 `--search quick`，優先取得可用的實測建議。未固定工作量時先跑較短的共同更新，保留最長樣本形狀；至多一次對鄰近較大批次與其控制組使用相同的擴大樣本，而非掃描最大容量。複測暫定推薦及至多一個具競爭力的高雜訊對手，速度差距很大時不因雜訊就當成平手。依賴梯度累積的通訊、傳輸優化須實測至少兩個 microbatch。只對選定配置，在工作量與預算允許且尚未實測時補做完整設定的更新（一次暖機、一次計時）；過大的未測工作量仍僅是速度推估，完整更新確實失敗則該配置失效。各硬體策略共用有限的失敗救援次數，避免不同救援佇列反覆啟動，但保留獨立硬體策略及明確要求的比較。未指定 `--budget-seconds` 時不設預設總時間上限。較大未測批次及執行變體保留給完整搜尋。指定 `--search thorough` 或明確指定 `--compile auto` 會實測編譯；有資料或指定 `--max-steps` 可估算訓練量時才推薦自動編譯，時長未知則仍回報穩定速度與回本步數。重算、預取、FSDP2 通訊和編譯共用整體測速預算。推薦新設定需保留逐卡顯存餘裕，且穩定加速能抵銷額外暖機時間。

CPT 吞吐量的完整搜尋（`--search thorough`）會在不更改使用者指定架構及手動固定設定的前提下，實測相容的執行優化：standard／chunked／streamed 與已安裝的 fused／cut CE、原生／PyTorch GDN、可用的 FlashAttention 與 Liger 解碼核心、支援裝置上的 FP8 tensorwise／rowwise（Plan 專用 `--float8 auto`）、TF32、選擇性重算、DDP／FSDP2 通訊（含兩種預取深度及主機 RAM 足夠時 AdamW CPU 訓練狀態 offload）、H2D 與依準備資料長度測試 CPU 預取。CPU 預取計時包含相同合成 token 的快取解碼，不代表實際語料的磁碟吞吐。若預計有週期 checkpoint、主機 RAM、輸出磁碟及剩餘時間足夠，另實測完整同步／背景儲存及後續更新。`--prefetch-depth 0`、`--async-checkpoint-mib 0`、`--float8 off` 可固定關閉，原訓練預設不變。輸出的 `train` 指令固定已完成且通過檢查的實測最佳組合，非估算或全域最佳保證。精度與優化器的安全選擇規則仍獨立於執行加速，不會為了速度擅自把較安全的精度換成 FP16。

即使使用 `--no-benchmark`，Plan 也會顯示實際輸出磁碟剩餘空間；估計無法容納存檔尖峰時，不推薦訓練指令。可用 `--keep-checkpoints N` 指定更多普通存檔，或更換 `--output` 磁碟。寫入失敗時僅清除此次不完整的暫存檔，保留上一份完整存檔，並讓所有分散式 rank 收到錯誤。可用空間估計不保證配額或其他程序不會同時占用磁碟；best 存檔另需空間，多資料集最佳模型選擇最多支援兩份普通存檔，以保留對應 best 恢復點。

顯存篩選會先組合 loss、activation 儲存、相容注意力核心、packing、模型分割位置與 DDP 卡數，再評估能否運行。例如較小 CE chunk 可解鎖更多 DDP GPU，FlashAttention 可與 activation offload 合用或解鎖不重算。若常駐訓練狀態可放入顯存，但核心的暫存顯存無法可靠估算，仍可在預算內啟動明確配置的隔離實測。必須完整通過 forward、backward、optimizer update 與逐卡實測餘裕才可推薦，估算未通過本身不會被當成可運行。


### 工具分工與記憶體設定

- `doctor` 逐卡檢查裝置、套件與核心。`--mixed-precision auto` 在原生支援時選 BF16，否則選 FP32。檢查指定的訓練配置時，沿用 Plan 建議的 `--mixed-precision`。
- `doctor` 預設逐卡用 24 層窄版全開 KAI、`mix` 與 PyTorch GDN 跑兩步。Loop 閘門第一步更新後，第二步檢查十組梯度。`--gpu-smoke` 另檢查 checkpoint 儲存、載入與續跑。用 `--gpu-smoke off` 只查環境，`--check-ce` 核對 CE 後端，`--output FILE` 保存報告。小模型不需資料或預訓練權重。`--device cpu --gpu-smoke` 可在 CPU 測可攜路徑。
- `doctor --gpu-tests` 在獨立程序執行實體 GPU 回歸，預設沒有總時間上限，選填 `--budget-seconds N` 可限制整場；`--timeout N` 是無進度保護（預設 900 秒）。終端直接列出每個結果。可按順序選 `transfer`（非同步搬移）、`ce`（梯度與峰值）、`parallel`（雙卡 DDP 和管線）、`attention`、`resume`（原生 BF16 續跑）和 `gdn`。各組使用小型本地模型和合成資料。缺少硬體或選用套件會列為跳過。發生錯誤、逾時或完全沒有結果時回傳非零。需要留存結果時加 `--json FILE`。此模式與 `--gpu-smoke` 分開執行。
- `verify --focus execution` 比較重算、預取與 CPU 卸載，`verify --focus mp` 比較相同切點的串行與流水線 MP。變更硬體、精度、核心版本或程式路徑後，可針對該項重新驗證。
- `plan` 實際執行訓練更新，量測吞吐、每卡顯存與暖機成本。保留訓練本身的非有限值防護和必要的核心探測。跨配置的 loss 與梯度抽樣對照由 `verify` 執行。
- `smoke --kai --model MODEL --output DIR` 採用完整 KAI 預設（含 LastKV），實際跑一次全參數 SFT 更新。用 `--data DIR` 改採已審核的備妥切分，而非合成範例。
- `restore-run --repo OWNER/PRIVATE_REPO --stage cpt --output DIR` 將已完成的私人 Hub 備份驗證後還原，供 `--init-full DIR` 使用；詳見[限時與恢復](../guides/time-limits.zh-TW.md#還原已完成的階段以銜接下一階段)。
- `evaluate --dtype auto --attention-backend sdpa` 可減少已訓練模型的驗證記憶體用量。預設仍是 FP32 權重與 eager attention；比較 loss 時須沿用相同設定。非預設數值路徑不套用舊 baseline 差異，另行執行的能力 benchmark 使用自己的設定。
- `train` 預設 `--activation-checkpointing full`。選 `alternate` 每隔一層重算，`mixer` 只重算注意力或 GDN，`mlp` 只重算前饋層，`off` 關閉解碼層重算。`--activation-offload on` 可獨立將符合條件的 saved activation 搬至 CPU pinned memory；搭配 `--activation-checkpointing off --activation-offload on` 則不重算解碼層、改搬移保留的 activation。舊 `--activation-checkpointing offload` 等同 full 重算＋offload。`--activation-offload-mib` 預設每個程序最多保留 1024 MiB 的有效卸載資料；參數儲存、view、不支援及超過預算的張量留在 GPU。上限不是 pinned allocator cache 或整體 RSS 的保證。`--h2d-prefetch on` 用獨立 CUDA stream 預先搬移下一個微批，MP 流水線自行處理輸入。續跑時要保留這些設定，請再傳入旗標。
- Activation offload 目前支援 eager 單卡、DDP 與 serial MP；不支援 FSDP2／CP、MP pipeline、FP8 或 torch.compile 同時啟用。Plan 會實測有需要且可能可行的組合，純估算不計入 offload 節省。以 `--activation-offload off` 固定關閉。Verify 分別比較 full＋offload、no-recompute＋offload 與相同 checkpoint control，報告實際搬移／恢復量、pinned 峰值及回退。

<a id="plan"></a>
## 規劃：`./kai plan`

規劃工具會按目前 GPU 選擇配置；有明確指定的優化器、精度、視窗或多卡模式就保留。見[單卡、多卡與短測](../guides/multi-gpu.zh-TW.md#plan-before-training)。

| 參數 | 預設值 | 用途 |
| --- | --- | --- |
| `cpt` 或 `sft` | `cpt` | 選擇要新開的全量訓練階段。做 CPT 可省略。 |
| `--data DIR` | `data/cpt` 或 `data/sft` | 設定備好的資料路徑；各配置短測成功後，依這裡的實際監督 token 數估算訓練更新時間。 |
| `--output DIR` | `runs/cpt-01` 或 `runs/sft-01` | 未指定時依序找未使用的編號。有指定且尚未存在就保留該路徑；已存在時，規劃 `kai train` 會使用的 `run-NNNN` 子目錄。 |
| `--model MODEL` | 固定版 `Qwen/Qwen3.5-0.8B`（指令版） | 要從 Base 起跑可指定 `Qwen/Qwen3.5-0.8B-Base`，也可選其他相容的 Qwen3.5 Hub 模型或本機權重。 |
| `--revision REF` | 內建模型沿用固定版本；其他 Hub 模型用預設分支最新 commit | 可用 Hub commit、標籤或分支覆寫；建議指令會帶入解析後的 SHA。本機權重不用填。 |
| `--kai` | 關閉 | 整套 KAI 架構包含 Loop、Loop LoRA、S₀、Block AttnRes、ESC、Gated Residual、PLE、MTP 和 LastKV。LastKV 預設每塊 256 個 token。 |
| `--loop` | 關閉（Dense） | 規劃並產生採用 Loop 中間雙核心的訓練指令。 |
| `--loop-layers N` | 搭配 `--loop` 時為 `8` | 設定全新中央寬度。N 需為 4 的倍數且至少 8，並前後保留完整組；規劃與產生的指令使用相同寬度。 |
| `--loop-lora` | 關閉 | 需搭配 `--loop`。兩個核心的每一層都在第二輪對 DeltaNet 或全注意力投影，以及 MLP 投影加入 LoRA。新建時第二輪獨立訓練兩組 RMSNorm。 |
| `--loop-lora-rank R` | 新建為 `8` | 需搭配 `--loop-lora`。續訓與沿用既有 LoRA 時省略即可繼承原值。 |
| `--lastkv-chunk-size N` | `--kai` 時為 `256`，其餘關閉 | 使用 LastKV，每區塊 N 個解碼器輸入 token。會改變注意力歷史，續訓或轉階段時須沿用 N。 |
| `--s0` | 關閉 | 每個 Gated DeltaNet 層各有一份可訓練的初始記憶，從零開始，與主幹一起更新。 |
| `--block-attnres` | 關閉 | 每四層讀取前面各組的更新，以零初始化閘門加回殘差。 |
| `--esc` | 關閉 | 各層首次執行前，用獨立的零初始化係數加回正規化後的輸入 embedding。 |
| `--gated-residual` | 關閉 | 在 Dense 或 Loop 使用初始化不改輸出的殘差閘門。 |
| `--ple`／`--ple-groups 1,3,5` | 關閉／依深度自動選擇 | 計入 N-gram 表與各組讀取器；雙卡分層只試序列 MP。 |
| `--optimizer {auto,adafactor,adamw,muon,lion,mix}` | `auto` | 同一配置放得下時，CPT 在原生 BF16 卡上偏好 Muon，SFT 偏好 AdamW；顯存吃緊時可選 Adafactor。指定名稱就固定。 |
| `--optimizer-config JSON` | 內建預設配置 | 搭配 `--optimizer mix` 自訂每組優化器、weight decay、學習率。 |
| `--mixed-precision {auto,bf16,fp16,off}` | `auto` | 有原生 BF16 優先使用。沒有就先估 FP32；CPT 只有在較穩健的配置都放不下時才建議 FP16 並警告。SFT 要手動選 FP16。 |
| `--tf32 {auto,on,off}` | `auto` | 選用的顯卡支援時，預設允許適用的 FP32 運算用 TF32；與混合精度獨立。 |
| `--goal {auto,fit,throughput}` | `auto` | 預設測吞吐，停用測速時選 fit。`fit` 優先少用 GPU。`throughput` 先估算，再短測有競爭力的配置並複測決選組。 |
| `--parallelism MODE` | 不設定則自動選擇 | 指定後只評估該模式。一般有 `ddp`、`fsdp2`、`mp`、`mp-pipeline`。Dense CPT 另有 `cp`、`cp-fsdp2`。 |
| `--max-length N` | 先試 `4096` tokens | 只有沒指定時才會嘗試縮短。 |
| `--loss-backend` / `--logit-chunk-size` | `auto` | 有測速的 CPT 依精度、套件與顯存篩選可用的 CE。可指定後端或分塊大小。 |
| `--liger-chunk-mem-const N\|auto` | `auto` | Liger fused CE 的 workspace factor。自動目標是每 tile ≤128 個位置；1 為舊行為。舊 checkpoint 保留其設定。 |
| `--liger-ce-mode {forward,deferred}` | `forward` | Liger 前向預算梯度或延遲至 backward。deferred 需要 Liger ≥0.8.7，會重算 logits 並共用 MTP 權重梯度。 |
| `--[no-]compare-streamed` | CPT 自動 | 自動選 CE 時，允許在多塊投影的 FP32 或 BF16 吞吐量搜尋中加入 streamed。 |
| `--[no-]compare-fused` | CPT 自動 | 有測速的 CPT 在 BF16／FP32 下自動納入已安裝的 Liger。指定 CE 或固定分塊大小會限制候選，可另加 `--compare-fused` 比較。用 `--no-compare-fused` 關閉額外比較。 |
| `--compare-hybrid` | off | 選用實驗性 FP32 Hybrid CE 的 Plan 比較；須 CUDA、Liger ≥0.8.7 及 `--mixed-precision off`。 |
| `--batch-size N` | 自動 | 固定每卡微批大小。省略時，throughput 可在符合全域批次的因數中挑選。 |
| `--packing {off,bucket,bfd}` | 自動 | 有準備好的資料時，throughput 可實測分桶和無 padding 打包。`bucket` 與 `bfd` 需搭配 `--token-budget`。[分組規則](variable-length.zh-TW.md) |
| `--token-budget N` | 不設定 | 設定每個微批的 decoder token 預算，自動決定樣本數。 |
| `--token-budget-scope {rank,global}` | `rank` | `global` 會把預算除以資料平行 rank 數與梯度累積數。 |
| `--packing-shuffle` / `--no-packing-shuffle` | 開啟 | 控制每輪依 seed 重新打包與打亂批次順序。 |
| `--epochs N` | `1` | 設定完整訓練輪數，並帶入建議指令。 |
| `--max-steps N` | 不限制 | 以實際訓練更新數封頂；各配置每次更新的全域批數可能不同。 |
| `--global-batch-size N` | 自動 | 固定短測和正式訓練每次更新的總樣本數。只考慮能被每卡 batch 乘上資料平行副本數整除的配置。 |
| `--gradient-accumulation N` | 依配置決定 | 固定每個 rank 累積的微批數。各配置的全域 batch 可能不同，不能和 `--global-batch-size` 同時使用。 |
| `--warmup` | 關閉 | 建議訓練指令會帶上自動學習率 warmup，不會改變測速暖身。 |
| `--wsd` | 關閉 | 在建議訓練指令帶上自動 WSD 排程。 |
| `--seed N` | `42` | 有步數上限而只跑部分 epoch 時，按此種子模擬正式訓練的資料順序。 |
| `--search {quick,thorough}` | `quick` | 先取得少數有實測支持的可用配置；完整搜尋則較廣地比較批次、CE 與執行變體。兩者不保證全域最佳。 |
| `--budget-seconds N` | 不限總時間 | 選填全部測速程序的總秒數上限，含啟動、暖身、重試、複測和編譯。每組獨立逾時保護仍保留。 |
| `--benchmark-startup-timeout N` | `900` | 建立模型／暖機階段無實際進度時的保護秒數。 |
| `--benchmark-timeout N` | `120`，依梯度累積調整 | 正式更新測速無實際進度時的保護秒數。 |
| `--gdn-probe-seconds N` | 無硬時限 | 明確限制 Gated DeltaNet 探測秒數，獨立於無進度保護。 |
| `--fsdp-policy` | 自動 | 指定 `--parallelism fsdp2` 可固定為 `full`、`keep`、`accumulate` 或 `keep-accumulate`。 |
| `--no-benchmark` | 關閉 | 只估顯存，略過所有合成短測。 |
| `--details` | 關閉 | 顯示顯存估算、各候選配置與測試診斷。 |
| `--json` | 關閉 | 輸出機器可讀的 JSON，而非一般文字。 |
| `-h`／`--help` | 關閉 | 只顯示說明，不探測 GPU。 |

啟用 token batching 且 `--data` 下有備好的 `train.jsonl` 時，JSON 規劃也會包含 `batching`（解析後的政策）與 `batching_metrics`（第 0 輪的 `packed_batches`、`valid_tokens`、`padding_ratio`、`packing_utilization`）。建議指令會保留原始預算、範圍與 shuffle 設定。Token batching 不支援 MP pipeline，請用單卡、DDP、FSDP2 或串行 MP；隔離與驗證細節見[變長序列打包](variable-length.zh-TW.md)。

在 Layout trials（第 4 階段）中，即時儀表會顯示各階段已完成的測試程序數、目前排入的候選數（後續候選依實測結果調整）、暫定領先配置，以及當前測試與步驟耗時。只有本次測速的更新次數有固定分母，整體搜尋不顯示虛假的百分比。終端機或 Notebook 執行成功後，會清除進度儀表並保留最終報告。

<a id="rl-data"></a>
## RL 任務資料：`./kai rl-data`

離線產生或檢查繁體中文代號更新題，不連網、不呼叫模型。每列包含 `family_id`、`prompt` 與嚴格 JSON 物件 `answer`；相關事件序列會留在同一家族。

| 指令 | 用途 |
| --- | --- |
| `./kai rl-data generate --output PATH --families 40 --variants 2 [--seed 42]` | 寫入新的 `.jsonl`。可使用 2–64 個獨立家族，每家族 1–8 個變體；不會覆蓋既有輸出。 |
| `./kai rl-data check --input PATH` | 用與產生器獨立的反向重播檢查可見事件，拒絕非法家族、重複 prompt 或錯誤答案。 |

產生的答案供 `./kai train rl --verifier json` 使用。來源 JSONL 應放在 Git checkout 外，再用 `./kai prepare rl` 建立訓練／驗證切分。

<a id="train"></a>
## 訓練：`./kai train`

在 Jupyter／Kaggle，先進入 KAI checkout，每次啟動 Notebook 核心只需初始化一次：

```python
%load_ext training.notebook
```

之後每個指令都可直接用原本的 CLI 參數，將 `!./kai` 換成 `%kai`，並讓指令獨佔一個 cell：

```python
%kai verify cpt --kai
```

其他範例：`%kai doctor`、`%kai plan cpt --data data/cpt`、`%kai bench-train --model Qwen/Qwen3.5-0.8B`。

`%kai` 使用既有的 Notebook 輔助函式執行同一個 CLI，優先使用 KAI checkout 的 `.venv`，若沒有則使用 Notebook 核心的 Python。執行時即時輸出 log；Doctor、Verify、有推薦結果的 Plan、Bench-train 成功完成後才清掉 cell、顯示結構化報告。失敗時保留診斷 log，退出狀態與指定的 JSON 檔案皆不受影響。需要從 Python 程式呼叫時，仍可使用 `training.progress_style.run_in_notebook([...])`。

真正的互動終端機亦會在成功完成同樣實驗後清掉可見畫面（保留 scrollback），再顯示相同結構化報告。pipe、重導向、非互動終端機與失敗指令不會清畫面。

一般 `!./kai …` shell 指令仍會即時輸出 log；前端支援時可原地更新一列進度，但 shell 子程序無法可靠清掉整個 cell。需要完整清理時請用 `%kai`。`plan --json` 仍維持原始 JSON 輸出。`%kai` 也支援 `train`（含 FSDP2／DDP，只有 rank 0 發送進度），不會清掉訓練 log。`clean`、`prepare`、`train` 原有進度條、摘要與指標保留；`--log-format json` 與 `metrics.jsonl` 不受影響。

要開始新的全量 CPT／SFT，可用 `plan` 給的指令；手動執行時請指定底模和輸出路徑。若輸出目錄已存在，新訓練會另外建立 `run-NNNN/` 子目錄。接上一階段或續訓時，請保留原本的模型來源。 若在 DDP／FSDP2 沿用輸出目錄，請讓 KAI 啟動各進程；直接用 `torchrun` 時，請傳入尚未使用的輸出路徑。

| 常用參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--model MODEL` | 無；新訓練必填 | 選相容的 Qwen3.5 Hub 模型或本機權重目錄。從 checkpoint 或上一階段接續時不必填。 |
| `--revision REF` | 內建 Qwen 模型自動用固定 commit | [內建 Qwen3.5 模型](architecture-lab.zh-TW.md)和本機權重不用填。要改用別的版本或另選 Hub 模型時再填。續訓沿用已記錄的版本。 |
| `--resume CHECKPOINT_OR_REPO` | 不設定 | `--resume runs/cpt-01/checkpoint.pt` 或 `--resume OWNER/PRIVATE_MODEL_REPO` 用已記錄的模型版本接續**同一階段**和優化器狀態。沿用原設定。若 `--output` 已存在，這次續跑會寫入新的 `resume-NNNN/` 子目錄。 |
| `--init-full RUN_DIR` | 不設定 | `./kai train sft … --init-full runs/cpt-01` 用 CPT 權重和原底模版本開始**新階段**，優化器重新初始化。 |
| `--epochs` | `1`，完整跑一輪 | `--epochs 2` 跑兩輪。 |
| `--max-steps` | 不設定，沒有步數上限 | `--max-steps 2000` 最多累計更新 2,000 次；輪數先跑完就先停。 |
| `--max-length` | `4096` tokens | `--max-length 1024` 可縮短視窗；續訓保留 checkpoint 記錄的長度。[SFT／QAT](../guides/training-stages.zh-TW.md#sft) 的上限包含對話歷史和最後回答。 |
| `--loss-backend {auto,standard,chunked,fused,streamed,cut,fused-hybrid}` | `auto` | CPU 和 CUDA 預設使用 PyTorch 分塊計算。TPU 只支援 `standard`。 |
| `--liger-chunk-mem-const N\|auto` | `auto` | Liger fused CE 的 workspace factor。自動目標是每 tile ≤128 個位置；1 為舊行為。舊 checkpoint 保留其設定。 |
| `--liger-ce-mode {forward,deferred}` | `forward` | Liger 前向預算梯度或延遲至 backward。deferred 需要 Liger ≥0.8.7，會重算 logits 並共用 MTP 權重梯度。 |
| `--logit-chunk-size N` | `auto` | 每次投影最多 256 個受監督位置，啟用 MTP 時為 128。只適用於 `auto`、`chunked` 或 `streamed`。 |
| `--attention-backend` | `auto`（CUDA 用 SDPA） | 可指定 `eager`、`sdpa` 或本機相容的 `flash_attention_2`、`flash_attention_3`、`flash_attention_4`。打包時用 `--varlen-attention`。 |
| `--fused-ops {torch,liger}` | `torch` | CUDA CPT／SFT 的 Qwen3.5 RMSNorm 與 SwiGLU。可與 CE 後端分開選，Plan 亦接受 `auto`。 |
| `--float8 {off,tensorwise,rowwise}` | `off` | 只在支援的 NVIDIA SM90 以上、BF16、單卡或 DDP 的 Dense CPT 明確啟用。需相容的 torchao，僅轉換通過檢查的大型投影，保留 FP32 主權重。 |
| `--async-checkpoint-mib N` | `0` | 定期存檔時額外 CPU 快照張量上限。超額改同步存檔。Plan 轉交參數，測速不包含寫檔。 |
| `--batch-size` | 每卡 `1` 筆 | `--batch-size 2` 每卡一次處理兩筆。 |
| `--packing {off,bucket,bfd}` | 自動 | 新訓練只給 token 預算時採用分桶。`bucket` 與 `bfd` 需搭配 `--token-budget`。[分組規則](variable-length.zh-TW.md) |
| `--token-budget N` | 不設定 | 依 decoder token 長度決定每個微批的樣本數；未開 `bfd` 時使用帶 padding 的 token 批次。 |
| `--token-budget-scope {rank,global}` | `rank` | `global` 把預算視為一次 optimizer 更新，再除以資料平行 rank 數與梯度累積數。 |
| `--packing-shuffle` / `--no-packing-shuffle` | 開啟 | 控制每輪依 seed 重新打包與打亂批次順序；續跑省略時沿用已記錄的政策。 |
| `--gradient-accumulation` | 累積 `16` 批 | `--gradient-accumulation 32` 會把每次更新累積的批次加倍，不必增加每卡 batch。 |
| `--optimizer` | 全量用 `adafactor` | 可改 `--optimizer lion`、`--optimizer muon` 或 `--optimizer adamw`。見[優化器怎麼選](optimizers.zh-TW.md)。 |
| `--optimizer-config JSON` | 內建預設配置 | 搭配 `--optimizer mix` 自訂每組優化器、weight decay、學習率。 |
| `--mixed-precision`、`--tf32` | 省略時保留原行為 | 照抄 `plan` 給的設定。要使用 FP32 且不用 TF32，就同時加 `--mixed-precision off --tf32 off`。 |
| `--learning-rate` | 全量 CPT：Adafactor 相對步長上限 `3e-4`；Muon／AdamW `2e-5` | 例如 `--optimizer adamw --learning-rate 1e-5`。見[各階段預設](optimizers.zh-TW.md#learning-rate)。 |
| `--warmup` | 關閉 | 依準備好的訓練資料、全域 batch、梯度累積、epochs 和更新上限，自動選 warmup 步數並顯示比例。 |
| `--warmup-steps N` | `0`（關閉） | 第 1 次更新用 `目標 LR/N`，線性加到第 `N` 次的目標 LR，之後維持。計的是 optimizer 更新，不是微批。Adafactor 會暖身相對步長上限；續跑可省略這個旗標，會接續原設定。 |
| `--wsd` | 關閉 | 自動安排暖身、維持和衰減，不用指定各階段的比例。 |
| `--skip-bad-batch` | 關閉（遇異常即報錯） | 放棄整次異常 optimizer 更新嘗試，包含其累積的所有微批；不往前推進權重、LR 或 MTP 排程。 |
| `--max-consecutive-bad-batches N` | `3` | 連續第 N 次異常時停止，須搭配 `--skip-bad-batch`。 |
| `--max-bad-batch-ratio R` | `0.05` | 若包含本次的累積跳過數超過 R × max(20, 含本次的總嘗試次數)，即停止；須搭配 `--skip-bad-batch`，R 介於 (0, 1]。 |
| `--save-every` | 每 `50` 次權重更新 | `--save-every 100` 改為每 100 次更新存一次。訓練結束仍會存。 |
| `--keep-checkpoints N` | `1` 份 | CPT/SFT/QAT 保留 N 份普通完成存檔（含 `checkpoint.pt`）；寫入還需一份暫存空間。Plan 實測前檢查目標磁碟，Train 開始更新前及每次寫入時重新檢查。 |
| `--validation-windows N` | `128` | CPT、SFT 與 QAT 的最多驗證列數。新訓練依監督目標長度分四位群，以 SHA-256 排序並按最大餘數法配置比例，最後恢復原始順序分批。上限、seed、分層、所選列 ID 摘要與所選監督 token 數都會進入續跑簽章。舊 CPT 續跑保留原本前綴；舊 SFT 續跑保留完整切分。 |
| `--validation-config PATH` | 未設定（舊版驗證） | 用 YAML 啟用[多層級、多資料集驗證](validation.zh-TW.md)。資料集路徑以 YAML 所在目錄為基準；Quick 預設週期性成本上限 3%，Full 為 2%。 |
| `--validation-tokens N` | YAML 的 Quick 設定 | Quick 驗證的監督 token 硬上限。須搭配 `--validation-config` 或可續跑的驗證 checkpoint。超過剩餘預算的整列會跳過。 |
| `--eval-batch-size N\|auto` | YAML 設定 | 驗證專用 batch size，與訓練獨立。`auto` 會探測實際轉換後的完整批次，遇到 OOM 退回 1。有效值會寫入 checkpoint 供續跑沿用。 |
| `--eval-every N` / `--eval-every auto` | `auto` | `auto` 量測初始驗證與前三次成功權重更新，以 `median`（或 `ema`）聚合，再選出讓週期性驗證時間約佔訓練更新時間 `5%` 的間隔（最小為 1）。第一次週期性驗證完成後會重新校準一次。間隔從本次輸出的成功更新開始計算；若大於剩餘訓練，只會做初始與最終驗證。`--eval-every 100` 每 100 次更新驗證一次；`--eval-every 0` 關閉週期性驗證。開始與結束仍會驗證。校準輸入與算出的間隔會記錄在 metrics、`run.json` 和 `summary.json`；週期性驗證列包含 `validation_loss`、時間、額外開銷與 `validation_kind="periodic"`。搭配驗證 YAML 時，`auto` 使用設定的 Quick／Full 預算；`0` 關閉兩個週期性層級。續跑省略時沿用已存政策。 |
| `--calibration-method {median,ema}` | `median` | 自動校準的聚合方式。`ema` 使用固定 `0.5` 平滑係數；兩種方法都會等三次成功更新後才計算。 |
| `--save-best` | 關閉 | `--save-best` 在選用的驗證分數改善時，寫入經寫入後核對的 `checkpoint.best.pt` 與原子式 `checkpoint.best.json` 校驗旁檔。須搭配 `--eval-every > 0` 或 `auto`；`summary.json` 記錄原始 `best_validation_loss`／`best_step` 與選用分數 `best_score`。最佳狀態只屬於本次輸出目錄。搭配驗證 YAML 時，只有完整、有限且可比較的 Full 結果符合資格，且必須有 `validation.selection`。 |
| `--best-loss-ema ALPHA` | `0` | 搭配 `--save-best`，以驗證 loss 的 EMA 選 checkpoint。`0` 使用原始 loss，`1` 等同原始 loss；中間值只平滑挑選分數。最佳原始 loss 與步數仍以實際值為準。須搭配 `--save-best`。只適用舊版；多資料集挑選使用 YAML 設定的原始目標分數。 |
| `--keep-best-previous` | 關閉 | 搭配 `--save-best`，把被替換的最佳 checkpoint 與旁檔輪轉為 `checkpoint.best.prev.pt`／`.json`。主檔損壞時可回退到前一份已核對的最佳結果；多資料集驗證會自動保留前一份最佳結果，供一般 checkpoint 恢復。 |
| `--restore-best PATH` | 未設定 | 從最佳權重開始新訓練，重設優化器、scaler 和資料游標。PLE 模型需加 `--ple` 並沿用原模型與架構。省略 `--ple-groups` 即沿用原群組。訓練器會還原並核對原始詞組索引，混合優化器使用已訓練 PLE 的學習率。實際載入的檔案、SHA-256 和步數記在 `run.json`。不可與 `--resume`、`--init-full` 或 `--dry-run` 同用。 |
| `--kai` | 關閉 | 整套 KAI 架構包含 Loop、Loop LoRA、S₀、Block AttnRes、ESC、Gated Residual、PLE、MTP 和 LastKV。LastKV 預設每塊 256 個 token。 |
| `--loop` | 關閉（Dense） | 開啟 Loop Transformer。 |
| `--loop-layers N` | 全新 Loop 為 `8`；續跑時繼承舊值 | 調整中央寬度（4 的倍數、至少 8）。resume 與同類型轉移省略它就保留確切的舊區間；明確指定衝突寬度會被拒絕。 |
| `--ple` | 關閉 | 注入 N-gram 查表特徵；用 `--ple-groups` 控制注入位置。 |
| `--loop-lora` | 關閉 | 需搭配 `--loop`。兩個核心的每一層都在第二輪對 DeltaNet 或全注意力投影，以及 MLP 投影加入 LoRA。新建時第二輪獨立訓練兩組 RMSNorm。 |
| `--loop-lora-rank R` | 新建為 `8` | 需搭配 `--loop-lora`。續訓與沿用既有 LoRA 時省略即可繼承原值。 |
| `--lastkv-chunk-size N` | `--kai` 時為 `256`，其餘關閉 | 使用 LastKV，每區塊 N 個解碼器輸入 token。會改變注意力歷史，續訓或轉階段時須沿用 N。 |
| `--s0` | 關閉 | 每個 Gated DeltaNet 層各有一份可訓練的初始記憶，從零開始，與主幹一起更新。 |
| `--block-attnres` | 關閉 | 每四層讀取前面各組的更新，以零初始化閘門加回殘差。 |
| `--esc` | 關閉 | 各層首次執行前，用獨立的零初始化係數加回正規化後的輸入 embedding。 |
| `--gated-residual` | 關閉 | 開啟每層內的殘差閘門。 |
| `--mtp` | 關閉 | 重用原廠 Qwen3.5 MTP block 做多步輔助預測。見 [MTP 設定](mtp.zh-TW.md)。 |
| `--mtp-min-depth` | `1` | 隨機抽取的額外預測步數下限。 |
| `--mtp-max-depth` | `2` | 隨機抽取的額外預測步數上限；範圍可設在 1–3。 |
| `--mtp-depth N` | 不設定 | 手動固定深度，不可和上下限一起用。 |
| `--mtp-weight` | 開啟 MTP 時為 `0.3` | `--mtp --mtp-weight 0.1` 可降低輔助損失的權重。 |
| `--parallelism {ddp,fsdp2,mp,mp-pipeline,cp,cp-fsdp2}` | 不指定，用單張卡 | 長序列 CPT 可另選 `cp` 或 `cp-fsdp2`。見[多卡指南](../guides/multi-gpu.zh-TW.md)。 |
| `--ddp-batched-grad-copy` | 關閉 | DDP 或 CP 合併每個梯度桶的複製操作。 |
| `--fsdp-prefetch-depth {0,1,2}` | `0` | 0 沿用 PyTorch 預設，1 或 2 在一般 Dense FSDP2 額外預取指定層數，會多占顯存。 |
| `--nproc N` | 多程序預設 2 | 指定 DDP、FSDP2 或 CP 的本機程序數量。MP 以單一程序使用至少兩張卡，可用 `--mp-size N` 限定卡數。 |
| `--hf-repo` | 用 `HF_CHECKPOINT_REPO` 的值；兩者皆未設定就不上傳 | `--hf-repo OWNER/PRIVATE_MODEL_REPO` 可啟用本次訓練的備份，並覆蓋 shell 的設定。 |
| `--hf-upload-every N` | 啟用備份時預設 1 | 每 N 次排程存檔上傳；0 表示只在完成、保險計時存檔或限時暫停時上傳。 |
| `--wandb-project PROJECT` | 新訓練用 `WANDB_PROJECT`；未設定則不監控 | `--wandb-project kai-training` 開啟監控；用 `--resume` 會接回原 W&B run。 |
| `--checkpoint-after` / `--time-limit` | 不設定 | 從啟動時計時，到點後第一個安全更新邊界強制存一次檔；若已配置私人 repo 即上傳，之後繼續訓練。 |
| `--stop-after` | 不設定 | 明確要求在牆鐘時間期限前安全暫停；須配置私人 Hub repo，與保險計時互斥。見[計時功能](../guides/time-limits.zh-TW.md)。 |
| `--upload-buffer` | 僅限 `--stop-after`：`15m` 和總時間 `20%` 中較短者 | 為明確的安全停訓期限預留存檔及上傳時間。 |

### RL 專用參數

`./kai train rl` 預設使用 `--max-steps 100`、`--max-length 512`、`--max-new-tokens 32`、`--group-size 4`、`--save-every 10`、`--validation-prompts 32` 與 `--eval-every 0`。開始與結束仍會做貪婪驗證。

| 參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--verifier {exact,json}` | `exact` | `exact` 去除首尾空白後比對文字；`json` 要求兩邊都是只有唯一鍵的嚴格 JSON 物件，並比較欄位與 JSON 型別。 |
| `--probe-groups N` | 不設定 | 從冷凍的 SFT 權重取樣最多 N 個不同訓練題，不更新優化器、不上傳、不設限時、不用 W&B。不可與 `--dry-run`、`--resume` 或 `--finalize-only` 同用。`--output` 可省略；指定後會寫入 `metrics.jsonl` 與 `summary.json`。 |
| `--rollout-batch-size N` | `1` | CPU／CUDA 上可在同一群組內同時取樣最多 N 個回答。須介於 1 與 `--group-size` 之間；TPU 必須設 1。 |
| `--max-new-tokens N` | `32` | 每個回答的生成上限，包含停止 token；須滿足 `2 <= N < --max-length`。 |
| `--group-size N` | `4` | 每個訓練題的獨立樣本數，最小 2。獎勵相同的群組會跳過，消耗一次嘗試但不消耗 optimizer 更新。 |
| `--validation-prompts N` | `32` | 貪婪驗證題數上限，最小 1。 |
| `--eval-every N` | `0` | 每 N 次成功 optimizer 更新做一次貪婪驗證；0 表示只做開始與結束驗證。RL 不支援監督訓練的 `auto`。 |

RL dry-run 會列出判定器、群組與 rollout batch 大小、最多群組數、`max_sampled_tokens` 與預計 optimizer 更新數。Probe 與訓練摘要只彙總 rollout 結果和 token 數，不保存 prompt 或生成文字。

例如計畫更新 100 次，`--warmup` 會用前 10 次；計畫更新 1,000 次，會用前 55 次。訓練越長，暖身占比越低，上限是 1,000 步。只更新一次就用原本的學習率。可加 `--warmup --dry-run` 預覽；`--resume` 就算延長訓練，也會沿用啟動時選好的步數。

遇到非有限 loss 或梯度時預設停止，保存診斷與最新 checkpoint，不消耗異常嘗試；FP16 溢位先以較低 scale 重試同一批資料。開啟 `--skip-bad-batch` 後，只在安全限額內消耗資料嘗試，不消耗成功更新步數；超限則停止且保留異常嘗試以供再試。先查看 `failure.json` 的資料列／視窗索引及非有限梯度參數，再決定續跑。累積跳過與連續異常次數存入新 checkpoint；舊版 checkpoint 若未記錄連續次數，從零重新記錄，但累積跳過數仍保留。W&B 以 attempt 為歷史索引，另外記錄 `optimizer_step`、`skipped` 與累積跳過數。若整個此次訓練都未成功更新，會報錯而非顯示完成。請勿用此選項掩蓋系統性的數值不穩定。

### 詞表投影與交叉熵

CPT、SFT、QAT 和驗證都使用完整詞表。`standard` 一次投影整批目標。`chunked` 先略過右側 padding，再依位置分塊，最後按全域主目標 token 數正規化。一般訓練若只需一塊，就直接計算。多塊或 MTP 訓練會在反向傳播時重算投影，以額外運算換取較低的 logits 記憶體用量。分塊大小是固定上限，沒有自動測速調參。

`fused` 需要 CUDA BF16 或 FP32，以及支援 `accum_dtype` 的 [Liger Kernel](https://github.com/linkedin/Liger-Kernel) 與 Triton。Liger 自行分塊。CPT 吞吐量搜尋依預設分塊估計暫存空間，另計輸入與權重梯度，實測峰值必須通過各卡的安全餘裕檢查。`--no-benchmark` 下明確指定 fused 仍按完整投影保守估算。直接開始新訓練時，`auto` 仍使用 PyTorch。

用 `./kai verify cpt --focus long-ce --streamed --fused --cut` 比較單條長序列。`streamed` 以 PyTorch 逐塊算好輸入與輸出頭的一階梯度，省去反向重算投影，但完整權重梯度仍占顯存。僅支援 BF16 或 FP32。`cut` 使用 [Cut Cross-Entropy](https://github.com/apple-aiml-research/ml-cross-entropy) 融合投影與 CE，要求相容的 CUDA SM80 以上與 BF16。關閉梯度過濾，採用 FP32 累加。可用 `--focus kernels` 獨立驗證解碼層核心。各項需求見[驗證指南](../guides/verify.zh-TW.md)。

`doctor --check-ce` 比較 loss、隱藏狀態梯度與共享輸出頭梯度，並列出 standard、chunked、streamed、fused 和 cut 的狀態。standard、chunked 與明確指定的後端必須通過。其他核心如無法運行，會顯示原因。

```sh
./kai doctor --gpu-tests
./kai doctor --gpu-tests transfer ce parallel --budget-seconds 180
./kai doctor --gpu-smoke --output gpu-smoke.json
./kai doctor --gpu-smoke --check-ce --output gpu-smoke-ce.json
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
./kai doctor --check-ce
./kai doctor --check-ce --loss-backend streamed --mixed-precision off
./kai doctor --check-ce --loss-backend fused
./kai plan cpt --goal throughput --compare-fused --json
```

最後一個指令會在預算內比較符合條件的 CE 與 GPU 配置。直接執行 `recommended_usage` 即可套用勝出的後端與分塊大小。SFT 仍須加 `--compare-fused` 才會主動比較 Liger。

`--resume` 會沿用 checkpoint 的設定。更換後端、塊大小或已記錄的 Liger 版本會中止續跑。舊版 checkpoint 請省略這兩個旗標，以沿用原本的算法。

在 GPU 主機跑下列測試。先確認兩組設定都放得下，再看 JSON 裡的 `losses`、`peak_allocated_bytes_by_device` 和 `effective_tokens_per_second`。若要比較不同塊大小，可指定 `--baseline-loss-backend chunked --baseline-logit-chunk-size 128`。

```sh
python -m unittest -v tests.test_linear_ce
./kai bench-train --model Qwen/Qwen3.5-2B --stage cpt --device cuda \
  --max-length 2048 --gradient-accumulation 1 --baseline-loss-backend standard \
  --loss-backend chunked --logit-chunk-size 256 --json ce.json
```

`./kai bench-train` 加上 `--lengths` 或 `--chunks` 會比較多組 CE 設定。兩者都省略時沿用一般雙組比較。批次比較預設測試 1024、2048，塊大小為 256。只測一種長度可用 `--max-length 1024 --chunks 128 256`。所有組別共用相同的模型和訓練設定，請省略 `--baseline-*`、`--loss-backend` 和 `--logit-chunk-size`。CUDA 批次比較預設使用兩張 GPU，單卡請加 `--parallelism single`。預設每次更新用一個微批。終端會逐組顯示結果，最後用表格列出各卡顯存峰值（GiB）、每秒 token 數與初始 loss。速度與 loss 的差異以相同長度的 `standard` 為基準，無法比較時顯示 `-`。加上 `--json ce.json` 才會逐組更新報告檔。

以下範例用兩張 GPU 比較固定版本的 Qwen3.5-0.8B。它會用 FP32、串行 MP、Adafactor 和相同的合成 CPT 批次。每種長度先跑 `standard`，再依序跑每個塊大小。同一輪測試會重用程序和相符的 GDN 探測結果。每組都重新載入初始權重、重設亂數種子並建立新的 optimizer。遇到 CUDA OOM、非有限數值，或清理後 PyTorch 顯存配置仍高於測試前，下一組會換新程序。終端分開顯示初始化與暖身時間，兩者都不計入吞吐量。比較更新前的 `initial_loss`、各卡的記憶體峰值及暖身後的吞吐量。加上 `--mixed-precision fp16` 可另測半精度。

```sh
./kai bench-train --model Qwen/Qwen3.5-0.8B --parallelism mp \
  --lengths 1024 2048 --chunks 256 512
```

### Token 預算批次規劃

`kai bench-train` 支援相同的 `--packing`、`--token-budget`、`--token-budget-scope`、`--packing-shuffle`，以及對應的 `--baseline-*` 選項。啟用時，每組 JSON 結果會記錄 `batching` 政策與 `batching_metrics`。這些數據是合成長度上的純 token 輪次規劃，不是 GPU kernel 實測；計時更新仍使用相同的舊版固定批次。

```sh
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda --max-length 2048 \
  --packing bfd --token-budget 4096 --token-budget-scope global --json batching.json
```

`kai doctor` 也接受相同的 batching 旗標，會在探測 GPU 前檢查組合是否合法。

## 訓練記錄與續跑

`--async-checkpoint-mib` 只讓一份已固定的 CPU 快照在背景寫入。複製到 CPU 和 FSDP2 集合仍在前景。預算只限制額外快照的張量，主機還需要容納原有狀態、Python 物件和檔案快取。下一次存檔、需要讀取該檔案的操作及結束前會等候完成。從 `summary.json` 的 `async_checkpoint` 檢查複製時間、等待時間、快照峰值與同步回退次數。背景寫入時間可能和訓練重疊。

- 每個更新的指標在輸出資料夾的 `metrics.jsonl`，結束時的驗證比較在 `summary.json`。驗證列會記錄監督 token 數、tokens／秒、經過時間、checkpoint 時間、wall time 與額外開銷；可延後的選用工作會標成 `periodic_deferred` 或 `best_checkpoint_deferred`。`summary.json` 總計驗證／checkpoint 時間，並記錄校準輸入、延後次數與最佳分數。若腳本需要機器可讀的主控台輸出，用 `--log-format json` 或 `KAI_LOG_FORMAT=json`。
- 若 CPT 設為 4,096 tokens、每卡 1 筆、累積 16 批，視窗填滿時每張卡約處理 64K tokens／更新；以 `metrics.jsonl` 的實際數量為準。
- [備份與續跑](../guides/time-limits.zh-TW.md#重試或續跑)說明同階段續跑、資料指紋與 Hugging Face 備份。切換到 SFT 則用 [`--init-full`](../guides/training-stages.zh-TW.md#sft)，不是 `--resume`。
- 若要記錄曲線，見 [Weights & Biases](../guides/wandb.zh-TW.md)；測試本機環境則見 [GPU 安裝指南](../guides/environment.zh-TW.md)。

## 獨立多資料集評估

`./kai evaluate` 可對已存 KAI checkpoint 執行 Quick 或 Full 驗證，不建立 optimizer：

```sh
./kai evaluate --checkpoint runs/cpt-01/checkpoint.best.pt \
  --validation-config configs/validation.yaml --mode full \
  --output reports/cpt-01-full --device cuda
```

`--mode quick|full` 與 `--validation-config` 為必填。`--batch-size N|auto` 控制驗證批次，`--max-length N` 覆蓋 checkpoint 的 tokenize 長度，`--benchmark` 執行 YAML 的 capability benchmark。格式、指標、挑選、報告與續跑行為見[多資料集驗證](validation.zh-TW.md)。

<a id="chat"></a>

## Checkpoint 互動對話

`./kai chat` 透過選用的 Gradio UI 提供已存 full-parameter KAI checkpoint。UI 依賴分開安裝；訓練與 `./kai chat --help` 都不需要 Gradio：

```sh
uv pip install -r training/requirements-chat.txt
./kai chat --checkpoint runs/sft-01 --device cuda
./kai chat --checkpoint runs/sft-01/checkpoint.best.pt --device cpu --port 7861
```

指令可接 checkpoint 檔案或 run 目錄；傳目錄時優先使用 `checkpoint.pt`，其次才是 `checkpoint.best.pt`。它會重建記錄中的架構、PLE index 與 MTP 模組，直接將完整 FP32 checkpoint 權重載入選定的推論儲存精度，且不建立 optimizer。模型設定與 tokenizer 檔案仍需要原底層 snapshot 或已 pin 的 Hub revision。checkpoint 若有記錄本地 snapshot 與 chat template 雜湊，載入時也會檢查。

| 參數 | 預設 | 用途 |
| --- | --- | --- |
| `--checkpoint PATH` | 必填 | Checkpoint 檔案或 run 目錄。 |
| `--device {auto,cpu,cuda}` | `auto` | 有 CUDA 時使用 CUDA，否則使用 CPU。可用 `CUDA_VISIBLE_DEVICES` 控制可見 GPU。 |
| `--dtype {auto,fp32,fp16,bf16}` | `auto` | 支援 BF16 的 CUDA GPU 使用 BF16，其餘 CUDA GPU 使用 FP16，CPU 使用 FP32。QAT 使用 FP32。 |
| `--attention-backend {sdpa,eager}` | `sdpa` | 注意力後端。 |
| `--parallelism {single,dual,auto}` | `single` | 單卡；可選雙 CUDA GPU 分片 Dense MLP 與詞彙輸出。auto 實測生成、僅在確認更快時選雙卡。 |
| `--no-prefix-cache` | 關 | 停用同一瀏覽器 session 的精確前綴快取重用。 |
| `--host HOST` | `127.0.0.1` | 綁定位址；預設只在本機提供，`0.0.0.0` 請只在可信網路使用。 |
| `--port N` | `7860` | HTTP port。 |
| `--share` | 關 | 建立公開 Gradio 連結；只在可信環境使用。 |
| `--system-prompt TEXT` | 未設定 | 在每段渲染對話前加入 system 訊息。 |
| `--max-new-tokens N` | `256` | UI 預設生成上限，範圍 1–4096；提示加生成長度超過模型上下文時會拒絕。 |
| `--temperature T` | `0.7` | UI 預設取樣溫度，範圍 `[0, 2]`；`0` 使用貪心解碼。 |
| `--top-p P` | `0.9` | UI 預設 nucleus sampling 機率，範圍 `[0.05, 1]`。 |
| `--seed N` | `42` | 每次生成前設定 seed，讓請求可重現。 |

對話請使用 SFT checkpoint。回答會邊生成邊顯示，啟動終端會記錄第一個實際生成 token 的延遲、解碼 tok/s 與重用的提示 token 數。短的首次提示直接走原生生成以避免額外 prefill；較長的對話才建立已完成訊息的快取。只有同一瀏覽器 session 內完全相符的 token 前綴才可重用；編輯、重試、切換 session 或取消時，不相容的狀態會捨棄。`--parallelism auto` 會在終端與介面顯示實際選擇；若完成兩組實測也會顯示單、雙卡的端到端與解碼 tok/s；只有 cached logits／greedy argmax 一致、兩組速率均有至少 5% 且不被試次雜訊掩蓋的增益，auto 才選雙卡。明確選擇雙卡同樣會檢查 logits，但不保證較快，目前仍須先在主卡放得下完整模型。CPU 主要用於本機測試。

## 評估與人工發版

`./kai eval` 接受 `--full-run`、選用的 `--prepared-data` 與預先封存的 `--seal`。搭配 `--full-run` 時可加 `--probe-writes`，將第一題提示的 ESC 與 PLE 寫入強度存到 `full/writes.json`。`--write-seal PATH` 只寫入目前 benchmark／解碼協定，不載入 Torch 或模型。Studio canary 必須使用 `base/full` 配對評估、綁定實際 prepared manifest，並在發版前填完所有 blind-review labels。

`./kai release verify|approve|check` 會離線驗證從 strict 兩段對話 `kai_sft_export_v3` export、prepared 資料、完成的 SFT training、checkpoint checksum、sealed evaluation 到人工 review 的整條鏈。`approve` 寫入新的不可覆寫 receipt；`check` 會拒絕與 approved receipt 不一致的產物鏈。完整指令見 [SFT Studio 指南](../sft-studio.zh-TW.md)。
