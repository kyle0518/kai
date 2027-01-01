# 用 kai verify 做消融驗證實驗

在目標 GPU 執行下列命令。Doctor GPU tests 和 Verify 預設沒有總時間上限，會嘗試完成所有相容的驗證項目。需要明確限制整場初始化、編譯、暖機、測量與複測時，才選填 `--budget-seconds N`。程序結束與釋放資源可能再花幾秒。終端直接列出每組結果，選填 `--json 新檔名` 可保存逐步時間。

Doctor GPU tests、Verify 皆保留獨立的無進度保護（`--timeout N`，預設 900 秒）；它不等於每組程序的固定總時長。Verify 看實際執行階段、完成更新及核心探測的進度，Doctor 看硬體檢查的進度紀錄。有新進度就續跑，單純顯示仍在等待的心跳不會重置保護。只有明確指定 `--gdn-probe-seconds N` 才另外限制 GDN 探測；指定總預算時則仍是整場的硬上限，以免程序卡死。

```bash
./.venv/bin/python kai verify
```

## 從驗證到正式 CPT

`doctor` 和 `verify cpt` 的綜合檢查會測全開 KAI。`plan` 和 `train` 只會啟用你指定的模型功能。可以一項一項選，也可以自行加上 `--kai`。以下三步在相同 GPU 環境執行。

```bash
./kai doctor --gpu-smoke --check-ce
./kai verify cpt
./kai plan cpt --model Qwen/Qwen3.5-0.8B --optimizer mix --data data/cpt \
  --max-length 1024 --budget-seconds 600 \
  --loop --loop-lora --s0 --block-attnres --esc --gated-residual \
  --ple --mtp --lastkv-chunk-size 256
```

1. Doctor 在每張卡用窄版 24 層混合模型、隨機權重和 `mix` 跑兩步。Loop 閘門從零開始，第二步才檢查第二輪 LoRA 與獨立 RMSNorm 的梯度。這個小模型用 PyTorch GDN，真實尺寸的 GDN 核心另行探測。`--gpu-smoke` 另驗證 checkpoint 續跑，`--check-ce` 核對 CE 後端。需要個別硬體回歸時另跑 `./kai doctor --gpu-tests`。
2. Verify 在目標模型上比較執行策略。先看 `Architecture`、分卡、樣本長度及 `Coverage`。碰到 `MISMATCH` 或 `FAILED` 要先處理。時間不足、缺套件、OOM 或使用 fallback 都不能證明原生優化有效。通過數值對照的策略仍可能較慢。
3. Plan 先估算顯存、挑候選，再依時間預算測速。確認 `Recommended usage` 中的架構、資料、精度、全域批次和顯存餘裕。短更新推算的速度仍需實際確認。複製它產生的 `./kai train cpt ...` 指令開始訓練。用真實資料檢查 loss、顯存，以及第一份 checkpoint 的續跑。合成更新不能證明收斂或語料品質。

### 綜合驗證的範圍

預設 `./kai verify cpt` 使用 Qwen3.5-0.8B、完整 KAI、`mix`、一輪暖機和三輪計時。預設最長 4096，必要時在合成測試中縮短，指定 `--max-length` 可固定。未指定布局時，工具估算每個群組的所有對照所需顯存；有多張 GPU 時，可單卡執行的獨立群組會並行分派到不同卡，各自在同一卡建立基準。多卡群組或單卡放不下的群組會在獨占階段執行，不與單卡試驗重疊。每個群組的比較固定分卡、精度及工作量，報告標明各自的對照；群組之間的 tok/s 不直接相除。明確指定布局或單項 `--focus` 時沿用原行為。並行仍可能共用 CPU、I/O，重要的速度結論另行單獨複測。正式訓練的布局由 Plan 測速選擇。

綜合實驗以 chunked CE 和完整重算為基準。每一列只換一個執行選項，固定模型功能與權重。省略 `--checks` 會自動嘗試 CE、重算、搬移、核心、packing 及編譯群組，為 packing 使用變長樣本、為重疊測試預留足夠微批。獨立 DDP／FSDP2／MP／CP 多卡策略比較不在預設範圍，由 Plan 選擇布局；需要時才指定 `--checks parallel` 或單項 `--focus`。其他群組如果因顯存不足而需要多卡，仍會使用多卡；只有想測部分群組時才指定 `--checks`；自動並行時按列出的順序分派，各路徑依序測其群組。每次命令預設不限總時間；選填 `--budget-seconds N` 才限制整場。

| 群組 | 執行內容 |
| --- | --- |
| `ce` | standard、streamed 和相容的 Liger fused（自動 workspace）、Cut CE |
| `checkpoint` | 隔層、mixer、MLP、關閉重算 |
| `transfer` | CUDA 預取與卸載，預設綜合驗證會預留兩個以上微批 |
| `kernels` | Liger 解碼器操作、原生 GDN 與 PyTorch GDN、相容的 FlashAttention；Dense BF16 的可用 FP8 另報速度與數值偏差，不當作 parity |
| `parallel` | 在所選布局比較 FSDP2 保留權重、延後同步與相容的預取，DDP 批次複製梯度，或相容的 MP pipeline；其他布局列為待另測 |
| `packing` | 分桶、實體預算 padded BFD、真正 padding-free BFD、同分組 padding 移除對照與相容的原生 packed attention/GDN，預設使用混合長度 |
| `compile` | CUDA 上分別編譯 MLP 或整個區塊，記錄實際產生的圖和暖機成本 |

```bash
./kai verify cpt --checks ce checkpoint
./kai verify cpt --checks parallel --parallelism fsdp2 --nproc 2
./kai verify cpt --checks transfer packing
./kai verify cpt --checks compile --budget-seconds 600
```

### 只重測需要修正的細項

`--list-trials` 列出所有精確的細項名稱及依賴，不需 GPU。已確認沒問題的項目可略過：

```bash
./kai verify --list-trials
./kai verify cpt --trials streamed fused fused-deferred compile-block offload-no-recompute
./kai verify cpt --checks packing --trials padding-free-matched --repeats 5
./kai verify cpt --checks compile --skip-trials compile-mlp
```

Notebook 直接使用同一參數，例如 `%kai verify cpt --trials streamed compile-block`。也能用 `--skip-trials NAME ...` 排除已知項目，不能同時使用兩種選擇方式。`--checks` 可以限制群組；有指定細項時，僅估算並執行所選候選與必要對照，同一 GPU lane 保留相同的基準、權重、布局、精度與工作量。選擇 `offload-no-recompute` 自動納入 `no-recompute`，`padding-free-matched` 自動納入 `bfd-padded`。若略過的項目仍是另一項的對照，會明確列為自動納入；chunked 基準則一定按需建立。

只用 `--trials` 而未指定 `--checks` 時，工具會把相容、可單卡容納的群組一併平衡分配，避免被需要獨占多卡的群組切開而重建同卡對照。明確指定 `--checks` 則保留群組順序。不同 GPU、精度、布局、權重設定或實際工作量不共用對照。各 lane 會列出真正的樣本數、解碼長度與監督 token，並顯示既有 worker 的 setup、warmup、timed 及各 phase 實際耗時（不增加測試）。初測速度差以相同更新前綴比較；表格的 own tok/s 使用各列自己的計時次數。Compile 若未量到明顯且一致的速度收益，不外推暖機回本步數。

報告及 JSON 的 `trial_selection` 區分 requested、auto_controls 和 filtered；`filtered` 表示主動略過，不是不相容或已通過。明確指定的 trial 若未獲得有效對照，單獨完成其基準也不算成功。細項篩選保留篩選前的群組工作量預設（原先 `--checks` 或完整預設）；需重現先前報告時仍要固定相同布局、長度、樣本數、shape 模式與其他選項。省略細項選擇時仍測完整預設群組，`--repeats N` 仍採原本的固定次數。

Liger fused CE 透過公開 functional API 根據實際監督位置數、隱藏維度、詞彙大小自動選擇 workspace factor，目標每個 projection tile 不超過 128 個位置（極長序列／小詞彙時最低 factor 1 仍可能超過）。它仍會保留每個 NTP／MTP 目標的權重梯度，不能保證比 chunked CE 快或省顯存。可加入 `--liger-chunk-mem-const 1`，在同一組對照及布局額外比較舊的 Liger factor 1；其他正整數也可。若要重現雙 T4、FP32、全 KAI 的混合長度測試：

```bash
./kai verify cpt --kai --model Qwen/Qwen3.5-0.8B --parallelism mp --mp-size 2 \
  --mixed-precision off --optimizer mix --max-length 768 --examples 4 \
  --checks ce packing --liger-chunk-mem-const 1 --json liger-workspace.json
```

比較 `fused/auto`、`fused/1` 和同一組 `chunked` 的數值、tok/s 與各卡顯存峰值；若重現既有測試，請固定相同的模型 revision 和 MP cuts。Plan 預設實測自動 workspace，也可用 `--loss-backend fused --liger-chunk-mem-const N` 鎖定一個候選；推薦訓練命令會保存所選 factor。舊 checkpoint 續訓保留 factor 1，不會默默切換至 auto。

新版 Streamed CE 對全 KAI 的 NTP/MTP 共用一份 FP32 LM-head 梯度，保留各目標原始 loss、權重及全域 NTP token 正規化。Verify 的 CE 群組也比較 `fused-deferred`：透過 Liger ≥0.8.7 公開的 per-token loss API，延後至 backward 並依實際 loss 權重累加同一份梯度；它會重算 projection，不保證較快。Plan 只依實測選擇，可用 `--loss-backend fused --liger-ce-mode deferred` 固定候選；舊 checkpoint 保持原 CE 路徑。用 `--chunk-size 256` 或 512 測 Streamed/Chunked 的較大分塊，用 `--liger-chunk-mem-const 128` 增加 Liger workspace 候選（128 是 factor，不是固定 tile rows）。

```bash
./kai verify cpt --checks ce --synthetic-shapes mixed
```

每個實際執行的 MTP depth 都有獨立的 loss／梯度 witness（首次對應 step 對齊）；額外診斷不計入 timed update。報告分別列出已驗與未出現的深度，不把未量到的深度當成已驗證。

全開 KAI 的 LastKV 需要分段注意力和獨立歷史，部分原生核心與管線模式不適用。**Coverage 只計算本次環境、布局和工作量下可執行的選項**。有指定總預算時，比較對照和反向複測共用預算。預設優先首輪覆蓋各群組，再做反向複測。報告區分 `matched`（數值匹配）、`drift-measured`（FP8 偏差量測）、`unavailable`（硬體或架構等不相容）、`deferred`（需另一布局或專項工作量）及未完成比較。`SCOPED COMPLETE` 表示當次可執行的範圍完整，但其他布局仍未測，報告會列出補測指令。時間不足、數值失敗或無任何有效對照都不會回傳成功。分卡或樣本改變時，請以新一輪的對照為準。

`--dense` 可改測原始模型。個別模型開關只測指定功能。選擇特定 `--focus` 時，請明確加上 `--kai` 以測試全開架構。專門診斷原始模型的模式會拒絕不相容的組合。

## 整套設定逐項消融

`--kai` 在 `plan`、`verify`、`train` 的 CPT 和 SFT 入口啟用相同的模型架構。包含 Loop、第二輪 LoRA 與獨立 RMSNorm、S₀、Block AttnRes、ESC、Gated Residual、PLE、MTP 和 LastKV。LastKV 預設每塊 256 個解碼器輸入 token，可用 `--lastkv-chunk-size N` 覆寫。一般消融的每一組都保留這些模組，包含 `all-off`。Plan、Train 和單項驗證省略全部架構旗標時沿用原本的 Dense 模型。

在終端看 `Architecture` 和 `LastKV` 可確認實際配置。單卡或串行 MP 的等長合成樣本跨越區塊時，`combo` 也會在暖機後檢查每層 LastKV 混合閘門的梯度。至少要有三個區塊才會讀到較早的共用歷史。若需續訓，把原本的區塊大小和其他架構設定一起帶入。

`--focus combo` 先跑 `combined`，再每次只換回一項基準設定。至少開兩項時，最後再測一次全部改回基準的 `all-off`。預設每個微批一筆、chunked CE、隔層重算、關閉編譯。下列命令預設沒有總時間上限；如需固定預算可加 `--budget-seconds 300`。

```bash
./kai verify cpt --focus combo --optimizer mix --max-length 512 --repeats 3
./kai verify cpt --kai --focus combo --optimizer mix --repeats 3
```

等長合成樣本在 CUDA 上先估算全部對照組的顯存，包括 MTP、重算、CE 和安全餘量。自動模式優先使用能容納整組的單卡，其次考慮 FSDP2 與串行 MP，整場固定切點和樣本。專項 KAI combo 合成比較從長度 1024 起，每個資料副本預設一個微批，H2D 預取需要兩個。未指定長度和分卡時，若預估容納不下整組，才會統一縮短合成樣本，並為 LastKV 保留至少三個區塊。其他組合預設至少四筆。指定 `--max-length` 會鎖定長度，指定 `--parallelism` 會鎖定分卡方式。資料集和 BFD 使用指定的工作量。

預估值無法保證實際配置能放入顯存。`OOM risk` 表示估算超過可用空間。暖機第一次更新會建立 optimizer 狀態，後續反向傳播還需要梯度與暫存張量。若第一個正式更新 OOM，檢查 `warmup peak`、`after warmup including gradients` 與 MTP 深度。縮小 CE chunk 可以減少同時存在的 logits，完整詞表權重梯度的大小仍由詞表和隱藏維度決定。

要重現 Plan 選出的執行方式，帶入相同的模型、架構、精度、CE、重算、分卡和批次參數。下例沿用某次雙卡 Plan 的第 6 層切點，其他模型應代入自己的切點。用 `--examples` 指定一次更新的全域樣本數。以四筆短測時，流水線填充比例可能和正式十六筆更新不同。

```bash
./kai verify cpt --focus combo --model Qwen/Qwen3.5-0.8B --optimizer mix \
  --parallelism mp-pipeline --mp-size 2 --mp-cuts 6 --batch-size 1 --examples 4 \
  --loss-backend standard --activation-checkpointing alternate --max-length 1024 \
  --repeats 3 --budget-seconds 300
```

| 功能 | 啟用範例 | 移除後的對照 |
|---|---|---|
| `ce` | `--loss-backend streamed`，也可用 chunked、fused、cut | standard CE |
| `checkpoint` | `--activation-checkpointing alternate`、mixer、mlp、off | full 全層重算（保留 offload 設定） |
| `activation-offload` | `--activation-offload on` | 同一重算策略、關閉 offload |
| `compile` | `--compile mlp` 或 block | eager |
| `packing` | `--packing bfd --token-budget 640` | 相同樣本、相同實體 token 預算，改用 padded BFD（分組可能不同）。變長核心固定使用 segmented |
| `h2d` | `--h2d-prefetch on` | 關閉 GPU 輸入預取 |
| `attention`、`fused-ops` | `--attention-backend flash_attention_2 --fused-ops liger` | 分別換回 SDPA、PyTorch |
| `pipeline` | `--parallelism mp-pipeline` | 固定 GPU 與切點，改跑串行 MP |
| `grad-copy` | `--parallelism ddp --ddp-batched-grad-copy` | 一般 DDP |
| `fsdp-keep`、`fsdp-accumulate`、`fsdp-prefetch` | `--parallelism fsdp2 --fsdp-policy keep-accumulate --fsdp-prefetch-depth 2` | 分別停用權重保留、延後同步、顯式預取 |

時間有限可加 `--ablate checkpoint ce`，按列出的順序只測這兩個移除項，略過額外的整體基準。啟用編譯時另報暖機和估計回本更新數。使用 `--data DIR` 會抽樣實際長度和監督量。權重及 token 仍為合成資料。

- `Speed` 是整套吞吐量除以移除該項的吞吐量後減一。`Peak saved` 是啟用該項節省的最大單卡峰值顯存比例。兩欄正數都表示有利。`overall` 是整套相對全部基準，單項效果不能相加。
- `Coverage` 列出有效對照數。超時、OOM 與跳過皆無速度結論。數值不符會判定失敗。時間足夠時，針對一組明顯差異反序複測，兩次都加速標為 `CONFIRMED`，兩次都降速標為 `HARMFUL`。
- `Architecture` 顯示固定的模型架構。預設 Dense，可選 `--loop --loop-lora`、`--s0`、`--esc`、`--block-attnres`、`--gated-residual`、`--ple`、`--mtp`、`--lastkv-chunk-size N` 等訓練開關。架構在整組中保持不變。模型品質需另用訓練和評估確認。

## 驗證訓練執行方式

```bash
./.venv/bin/python kai verify --focus execution --optimizer mix
./.venv/bin/python kai verify --focus mp --optimizer mix
./.venv/bin/python kai verify cpt --focus fsdp2 --optimizer mix --nproc 2
```

`fsdp2` 預設選剩餘顯存最多的兩張 CUDA 卡，亦可指定 `--nproc N`。每卡至少四筆樣本，固定分片、輸入和 CE。以 `full` 為基準，依序比較 `keep`、`accumulate` 和 `keep-accumulate`，檢查 loss、全域梯度範數和各 rank 的梯度抽樣。若有明顯加速且預算足夠，反向再測一次。只支援 BF16 或 FP32。

`execution` 以單卡完整重算為基準，逐一測試隔層重算、只重算注意力或 GDN（`mixer`）、只重算前饋層（`mlp`）與關閉重算。CUDA 另測預取下一個微批和卸載到 CPU。

`mp` 用相同的分層、初始權重和樣本比較串行與流水線。預設使用可切分的可見卡數，每張卡對應兩個樣本，每個微批兩個樣本。可沿用 Plan 的 `CUDA_VISIBLE_DEVICES`、`--mp-size` 和 `--mp-cuts`。顯存預檢按各卡分到的層計算。此測試預設使用 Dense 合成模型，亦可指定 Loop，仍須另做正式訓練的端到端驗收。

`doctor` 負責環境與核心檢查，`verify` 做跨配置數值對照，`plan` 負責測速與顯存選型。換硬體、精度、套件版本或執行路徑後，重跑受影響的測試即可。

## 每次只驗證一個瓶頸

每列是獨立實驗。先用 `plan` 找出接近的候選，再跑需要的那一列。下列範例沿用預設模型。若改用自己的模型，請在各組帶相同的 `--model`、`--optimizer` 與精度。每組預算包含啟動與暖機，超時或缺少對照時無法判定收益。

| 想確認的問題 | 命令 |
|---|---|
| CE 分塊時，預先算梯度值得嗎？ | `./kai verify cpt --focus long-ce --streamed --optimizer mix --max-length 2048 --repeats 3` |
| 有支援的本機套件時，融合 CE 能省多少？ | `./kai verify cpt --focus long-ce --fused --cut --max-length 2048` |
| 解碼層用 FlashAttention 或 Liger 有效嗎？ | `./kai verify cpt --focus kernels --max-length 2048` |
| DDP 合併複製梯度能省時間嗎？ | `./kai verify cpt --focus ddp --nproc 2 --optimizer mix` |
| 單一長序列跨卡後的吞吐和顯存有何變化？ | `./kai verify cpt --focus cp --nproc 2 --max-length 2048` |
| 已經分片模型權重時，切序列還有用嗎？ | `./kai verify cpt --focus cp-fsdp2 --nproc 2 --max-length 2048` |
| BF16 投影改成 FP8 的效能和數值偏差？ | `./kai verify cpt --focus float8 --float8 tensorwise --max-length 2048` |

`cp` 跟單卡比較同一條序列。`cp-fsdp2` 跟 FSDP2 比較，每個對照 rank 各有一筆完整序列，兩組的總樣本與監督 token 相同。`fsdp2` 另測向前預取兩層，LastKV 除外。原始對照放不下時，可記錄候選能否運行，不能計算相對加速。

`--streamed` 可用 FP32 或 BF16。`--cut` 需要相容的 Cut Cross-Entropy 與 CUDA BF16。`kernels` 固定 SDPA 對照，分別替換一個元件。缺少相容核心會列出跳過原因。FP8 僅在支援的 NVIDIA SM90 以上裝置搭配 BF16、torchao 時另行驗證。速度和首步偏差無法推論收斂品質，還要用相同資料比較驗證 loss。

## LastKV

```bash
./.venv/bin/python kai verify cpt --kai --focus lastkv --model Qwen/Qwen3.5-0.8B \
  --optimizer mix --max-length 1024 --repeats 3 --budget-seconds 300
```

單卡各測一次原架構和 [LastKV](../reference/architecture-lab.zh-TW.md#lastkv)，使用相同的合成序列、全層啟用重算與分塊 CE。每組先暖機一次，再計時三次更新。`--lastkv-chunk-size` 控制歷史區塊，`--chunk-size` 控制 CE 分塊，兩者獨立。請讓 `--max-length - 1` 大於兩個歷史區塊，才能測到更早的共用歷史。

- `First boundary gradients` 會檢查第一個區塊傳往後續區塊的 KV 和 GDN 狀態是否收到梯度，另檢查每層混合閘門。兩種架構的 loss 和梯度可以不同。
- `--kai --focus lastkv` 的 `without-lastkv` 對照組只關掉 LastKV，其他模型模組全部保留。若未指定其他架構模組，對照組會標為 `dense`。只有工作量、CE、裝置和 GDN 後端一致且兩組都完成才會比較。
- `Eval Full Attention KV saved` 單獨量測推論時，最後一個完整區塊邊界上的 KV 儲存量。它不含 GDN、權重和訓練中間張量。若推論沒有完成，請看 `Eval cache unavailable`。

可用 `--kai --focus fsdp2` 比較分片策略，或 `--kai --focus combo --parallelism mp` 測試串行模型平行。現有流水線無法同時傳遞 ESC、Block AttnRes、PLE 和 MTP 所需的跨層資訊，完整架構會排除 `mp-pipeline`。要為實際資料選擇執行方式，可用下列命令。

```bash
./.venv/bin/python kai plan cpt --kai --model Qwen/Qwen3.5-0.8B --data data/cpt \
  --optimizer mix --max-length 1024 --budget-seconds 600
```

## 比較 torch.compile

在雙 T4 等多卡環境中，先隔離一張卡，分別測試固定與混合形狀。同一條命令會用相同初始權重、資料、精度、loss 與 GDN 路徑，比較 eager、MLP 和 block：

```bash
CUDA_VISIBLE_DEVICES=1 ./.venv/bin/python kai verify cpt --checks compile --kai \
  --model Qwen/Qwen3.5-0.8B --parallelism single --mixed-precision off --optimizer mix \
  --max-length 768 --examples 4 --synthetic-shapes fixed --warmup-updates 2 --repeats 7 \
  --json compile-fixed.json
CUDA_VISIBLE_DEVICES=1 ./.venv/bin/python kai verify cpt --checks compile --kai \
  --model Qwen/Qwen3.5-0.8B --parallelism single --mixed-precision off --optimizer mix \
  --max-length 768 --examples 4 --synthetic-shapes mixed --warmup-updates 2 --repeats 7 \
  --json compile-mixed.json
```

也可用 `--focus compile --compile mlp|block --kai` 測單一範圍；指定 `--data DIR` 取樣準備好的資料長度，不再指定合成形狀。權重與 token 都是合成的，固定和混合短測都重複使用相同的一組樣本，而非模擬每一步出現新 shape。訓練使用自訂混合優化器時傳入相同的 `--optimizer-config 檔名.json`。

Qwen3.5 Dense 解碼層的 `mlp` 使用共享的 fullgraph 純張量 SwiGLU（含 Loop 第二次訪問的低秩投影）；`block` 另含 RMSNorm 和 Gated Residual 寫回。原本 Attention/GDN、LastKV/Loop 調度、PLE/MTP、CE/optimizer、activation checkpointing 與分散式 hooks 保持原路徑。Liger/FP8 等自訂核心保留 eager，不會用一般矩陣運算取代。兩者均使用動態形狀，不宣稱編譯整個 KAI。

先看數值檢查、實際每區域的編譯呼叫／目標、編譯圖數和 graph break。報告另列實體 batch 形狀與 guard failure（guard failure 不等於一次重編譯）；JSON 有暖機觀察到的區域 shape/stride。固定樣本長度也可能因 LastKV 尾段與 Loop 訪問不同而存在多種內部形狀。計時中仍產生新圖或未完整執行預定區域會標為無效，而不當成吞吐量通過。可提高 `--warmup-updates`，讓 eager 與 compile 都多做相同次數的完整暖機更新。額外暖機時間除以每步省下的時間即為估計回本步數。有編譯成功或數值吻合不代表一定加速；小幅速度差請獨占 GPU 反覆確認。

`kai plan cpt --optimizer mix --data DIR` 對實測決選配置比較重算、通訊、預取與編譯，只有完整測到預定編譯區域、穩定加速、顯存足夠並能抵銷暖機時間，才推薦自動啟用。沒有實體 GPU 實測前不預設加速收益。

## 預設快速篩選，按需精測

一般 `./kai verify cpt` 保留每個相容的加速項目，不再把所有候選都當作固定三次吞吐量實驗。每個相同硬體、精度、模型、長度與分組的對照組跑滿三次計時更新，候選先跑兩次。兩次都在 ±3% 內或一致較慢才可能提前結束（`SCREEN_SIMILAR`、`SCREEN_SLOWER`）。這只是初測，不是已確認沒有加速。可能加速、方向不一致、臨界差異都在同一 worker 原地加跑第三次；不重新載入或暖機。仍保留第一步 loss、完整梯度範數、梯度抽樣和原有編譯/原生核心檢查；`CONFIRMED` 才表示反序同條件複測也有加速。

未指定樣本數的快速混合長度工作量保留 max length，加上 3/8、1/3、1/8 的短樣本。例如 768、288、256、96 可同時形成實體預算 padded BFD、相似長度 Bucket、真 BFD 三種不同分組，不把單筆無 padding 當作 packing 無收益。MTP 暖機用最大指定深度，計時使用相同 min/max 深度序列；同長度、同深度配對的平均時間才比較吞吐。若候選僅測兩次，峰值顯存也只和對照的前兩次比較。這些只是代表性短測，Plan 才負責選最佳訓練配置。

快速測試的顯存預估與實際 worker 共享長度和各 rank 分組；padded BFD 以實體矩形計算工作量，padding-free BFD 以有效 token 計算。變長注意力估算以最長獨立樣本作為寬度，不將整個拼接列誤當成單一長序列。同分組的 padding-free-matched 保留 padded 控制組的 rank 與樣本成員。

H2D 預取的診斷顯示第一個不計時暖機更新的真實傳輸位元組數、張量筆數及 CUDA copy/compute stream 時間窗重疊。這不是硬體 profiler 的 DMA 與核心同時運作逐指令證明，也不計入測速；同一個合成 token 小批或非常少量 H2D 複製本來就未必有可觀加速。

`--repeats N` 明確要求完整固定次數（原始測量及原預設工作量），例如 `./kai verify cpt --checks packing --examples 4 --repeats 5`。有實際語料時用 `--data DIR`，重要微幅收益用相同硬體獨立重跑。`--examples N` 保留指定樣本數。

## 看效益診斷，而不只看 PASSED

最終報告第一部分是 Optimization benefit diagnosis，依每項技術的預期目標（吞吐、GPU 顯存，或兩者）及其自己的 matched control，列出：

- **PRIORITY REVIEW**：實測方向退步且沒有實質補償；先查核心、工作區與執行路徑，並不表示確定有程式錯誤。
- **NO MATERIAL BENEFIT**：正確性可能通過，但此工作量看不到具實用性的目標收益。
- **UNCERTAIN / NOT VERIFIED**：SCREEN 僅兩次初測、時間抖動、不同方向或沒有執行該路徑（如 Bucket 分組完全相同），不能下效益結論。
- **TRADEOFF / MEETS EXPECTED TARGET**：例如減少重算會多用顯存、CPU offload 可用速度換取顯存；顯示實測幅度，由實際資源限制決定是否值得。

報告用至少 5% 且方向一致的速度差、至少 5% 或 256 MiB 的實測顯存省量作為實用判讀門檻，而非統計顯著性保證。顯存負的 saved 表示用更多顯存。`standard` 和 `torch-gdn` 是原路徑參考時，摘要將同一配對方向反轉以評估 chunked CE / native GDN；不會跨不同 GPU lane 比較。FP8 只量測成本與偏差，不是品質驗證。JSON 的 `benefit_diagnostics` 保留分類、目標、對照、配對更新數、原始方向及數字，不額外啟動任何測試。

## 依問題分配時間

預設 `--focus all` 先比較兩種 CE 的單卡與可用的 DDP 配置。若有明顯加速，會依已完成組別的耗時估算反序複測所需時間，縮短後續分組與原生核心實驗可用的預算。時間不夠會略過部分實驗。下列命令可分開執行，每次各有自己的時間預算。

| 想確認的問題 | 命令 |
| --- | --- |
| 同樣工作量下，單卡和 DDP 各適合哪種 CE？ | `./kai verify --focus ce` |
| 單條長序列下，分塊 CE 可以節省多少顯存？ | `./kai verify --focus long-ce --max-length 2048` |
| 固定微批、分桶、無 padding 和舊版帶 padding 的 BFD 哪種較快？ | `./kai verify --focus batching --examples 16 --max-length 128 --token-budget 640` |
| 重新分組、移除 padding 和原生變長核心各有多少收益？ | `./kai verify --focus packing` |
| 在相同分組下，GDN 改用原生變長核心能提升多少吞吐量？ | `./kai verify --focus packed-gdn` |

`long-ce` 固定單卡、每步一筆合成樣本，預設長度 2048，因下一個 token 預測而有 2047 個輸入位置。`packing` 固定單卡，以 chunked 為起點，優先把時間留給原生核心，再視剩餘時間複測。這兩種模式都不啟用 DDP。不同模式或長度的結果應分開解讀。

`batching` 固定單卡和 chunked CE，對照組每個微批兩筆樣本。其餘各組都與這個對照組比較。每組會列出平均序列數、實體位置數和 padding 比例。無 padding 組使用分段 attention 和 GDN，可另跑 `packed-gdn` 檢查原生核心。這裡的短序列範例用來觀察每批多筆序列的情況，實際選型請用 `kai plan --goal throughput --data` 搭配準備好的資料目錄。

### 單獨比較 packed GDN

若 `packing` 在 `Probing packed Gated DeltaNet` 階段逾時，可改用 `--focus packed-gdn`。這個模式直接執行兩組單卡訓練更新。兩組都使用 FLA、chunked CE、相同的 BFD 分組與 segmented attention，先跑分段 GDN，再測原生變長 GDN。沒有原生核心時無法完成比較。若跑出明顯加速且時間足夠，會反序複測。

整輪預設沒有總時間上限，每組無進度保護預設 900 秒。終端會顯示首層卷積和 GDN 與分段參考值的比較耗時、Triton 調校、較慢的層以及檢查的總層數。這些檢查在訓練計時前完成。`--json 新檔名` 會保存探測進度，成功時另含每層耗時。若只要測一般 GDN 的啟動與快取，請使用 `--focus gdn`。

## 中斷測速

在 Linux 上，`kai plan` 與 `kai verify` 的每次測速都會由獨立程序監管。按 Ctrl+C、主程序退出或測速逾時後，監管程序會清理這次啟動的工作，包括另開 session 的 DDP 和 FSDP2 rank。若終端輸出阻塞，監管程序仍有獨立的最長執行時限。

中斷後可用 `nvidia-smi` 確認。舊版本已經留下的程序不會由新任務接管。請先核對 PID 與命令列，避免停止其他實驗。

## 顯存不足

`verify` 會先用和 `plan` 相同的模型形狀計算每張卡的最低顯存需求，並列出每張可見 GPU 的可用顯存。這個下限包含 FP32 訓練狀態與最大單次更新，尚未計入 activation 和 logits。通過檢查後仍可能 OOM。

單卡對照優先使用剩餘顯存最多的卡。自動模式只有一張卡符合時會略過 DDP。明確要求 `--parallelism ddp` 或 `--nproc N` 時，數量不足會在建立權重前停止。可用 `nvidia-smi` 查詢佔用，或透過 `CUDA_VISIBLE_DEVICES` 限制可用卡。顯存低於下限時縮小 CE chunk 無法解決問題。

## 找出 GDN 啟動慢在哪裡

```bash
./.venv/bin/python kai verify --focus gdn
```

這會選一張可用顯存最多的 GPU，沿用 verify 的模型形狀與精度，執行一般 GDN 的原生前向、反向和有限值檢查。第一輪成功後，用全新程序再跑一次，檢查跨程序重用。保留現有快取，不會清空或保證首輪是冷啟動。兩輪預設沒有共用總時間上限，每輪無進度保護預設 900 秒。可用 `--timeout` 調整，只有明確指定 `--gdn-probe-seconds` 時才額外限制探測。遇到錯誤或逾時會停止，沒有 PyTorch 替代路徑。此模式不建立模型權重、不測訓練速度，也不測 packed GDN。

終端會列出版本、形狀、載入階段、前後向呼叫時間與 Triton 調校狀況。每 10 秒列出累積 CPU 秒數和執行中函式。調校快取的 `hits` 和 `misses` 僅計入觀察到的 Triton 磁碟查詢，與編譯二進位快取分開。`main_trials` 與 `other_trials` 分別統計主執行緒與其他執行緒的候選測量次數，`prepared` 是平行預備完成的候選數。時間包含 CPU 與等待，CUDA 呼叫可能非同步。可選填 `--json 新檔名` 保存紀錄，或用 `--gdn-compile-workers 1` 限制預編譯。一般 verify 不啟用這些診斷掛鉤。

平行預編譯啟用時，`probe backward on calling thread` 表示反向探測由安裝 Triton 掛鉤的執行緒發起。CPU 工作池負責平行準備候選，GPU 仍依序測量各候選。探測結束後會恢復原本的 autograd 設定。首次遇到尚未調校的核心時，可查看 `preparing`、`parallel preparation` 和 `main_trials`。若調校快取已命中，直接使用快取即可，此時 `prepared=0` 屬正常情況。

## 冷啟動與逾時

終端會分別標出 GDN 探測、隨機權重初始化、模型放置、後端檢查及暖機。預設 GDN 探測沒有額外固定時間上限，受無進度保護；需要限制探測時才指定 `--gdn-probe-seconds N`。只有在還沒有完成對照組且探測逾時時，才會重啟同一組，後續統一使用 PyTorch GDN，略過原生 GDN 實驗。這種結果只適用於 PyTorch 路徑。相同實驗的 GDN 後端若不同，工具會跳過該比較。

- 用 `./.venv/bin/python kai verify --gdn-kernels off` 可直接測 PyTorch 路徑。
- 若只想給核心探測固定時間，可選填 `--gdn-probe-seconds N`。預設不設額外探測上限；無進度則由 `--timeout` 保護。總預算若有指定仍是硬限制。
- CUDA 子程序預設允許 Triton 重用核心調校結果。若環境已有 `TRITON_CACHE_AUTOTUNING` 設定，工具會沿用。每組的訓練更新、梯度核對與吞吐量都會重測。

Linux 上若工作目錄有足夠空間，第一組會把初始 FP32 權重暫存到匿名檔案。所需空間約每個參數 4 bytes，另保留至少 1 GiB。後續程序用私有記憶體映射載入，分別建立新的最佳化器。終端的 `Initial weights` 會顯示存入（saved）、重用（reused）或用固定種子重建（seeded）及所花秒數。無法存取暫存檔或空間不足時會重建。結束後系統回收檔案，跨次執行不共用權重。

## 實際測量範圍

各組在獨立程序使用同一份模型設定、固定種子的隨機權重和 token ID，執行完整的 forward、backward、梯度裁剪和 optimizer step。相同樣本在各組保有相同的 ID、長度及監督範圍。多卡固定全域工作量，計時採最慢 rank。每組預設暖機一步，綜合快速驗證共用對照三次、候選自適應兩到三次計時。下表為 `--dense` 原始模型的實驗，以五次更新的中位數算每秒監督 token，也顯示有效 token/s 與每卡 PyTorch 配置的顯存峰值。表格的顯存節省比例比較各組最高的單卡峰值。

| 實驗 | 對照組 | 變更 |
| --- | --- | --- |
| standard | 基準 | 一般交叉熵，預設每批兩筆 |
| chunked | standard | 分塊交叉熵，預設每塊 256 |
| ddp-standard | standard | 一般交叉熵，將相同的微批次分給多張卡 |
| ddp | chunked | 分塊交叉熵，將相同的微批次分給多張卡 |
| bfd-padded | chunked | 以列數乘以最長 decoder 長度限制實體預算，仍補齊長度 |
| padding-free | chunked | 真正 BFD 以有效 decoder token 加總打包，測整體收益 |
| padding-free-matched | bfd-padded | 保留安全 padded BFD 分組，僅移除 padding；沒有 padding 時略過 |
| fused | standard 或 chunked | 選填 `--fused` 測試 Liger |
| attention、gdn | padding-free | 每次只換一種原生核心 |
| both | attention | 原生 attention 上再加原生 GDN |

首輪分組相同時沿用先前對照組。反序複測會重新執行兩組並列出 `Reverse pair`。BFD 可能增加補齊後的總長度，執行前會依先前的更新耗時和補齊後的位置數估算時間，剩餘預算不足時略過。標準 CE 記憶體不足時，可完成的 chunked 會成為新基準，兩者間沒有可報告的加速比。缺少原生核心時顯示 FALLBACK 或 SKIP。時間用完、啟動逾時或 OOM 都會保留先前測量，不能當成勝出或落敗。

## 如何判讀

表格的 `tok/s` 是全域監督 token 吞吐量。`vs ctrl`、`Peak saved` 和判定都以該列的 Control 為準。`vs standard` 另列相對於單卡 Standard CE 的速度差，只有與該基準直接核對數值通過才會顯示。`--focus packing` 會改列 `vs chunked`，用原始分組的分塊 CE 衡量整體收益。Padding-free 的 `vs ctrl` 衡量真正打包相對於固定批次的整體收益；padding-free-matched 才衡量在相同分組下移除 padding 的效果。

例如 DDP 比 chunked 快 35.8%，但 chunked 本身比 standard 慢 10.1%，合計相對 standard 約快 22.1%。

- 首次更新核對監督和有效 token 數、loss、裁剪前完整梯度範數，以及裁剪後每個參數最多 16 點的梯度抽樣。FP32 的 loss 絕對誤差上限為 0.0001，梯度相對誤差上限為 0.001。混合精度容許值分別為 0.03 和 0.08。MISMATCH 會讓指令失敗。
- FASTER 或 SLOWER 要求速度變化超過 5% 和兩倍相對中位數絕對偏差，且至少八成對應步驟同方向超過 2%。偏差超過 10% 標 NOISY。差異小標 SIMILAR，證據不足標 INCONCLUSIVE。
- 有時間時，從 FASTER 組中選擇監督 token 吞吐量最高者，與原對照組換順序再跑一次。兩次都達門檻才標 CONFIRMED。這是短測的重現性指標。沒有完整的正確對照，或出現數值錯誤，會回傳非零狀態。退出碼 0 僅代表至少有一組可比且未發現錯誤。
- 此工具用來檢查指定形狀下的訓練效率與初步數值一致性。不能推論長跑收斂、最終品質、資料讀取、驗證或存檔開銷。可搭配 `kai train` 的 `--profile summary` 檢查實際瓶頸。

## 帶入目標工作負載

```bash
./.venv/bin/python kai verify sft --model Qwen/Qwen3.5-2B \
  --data data/sft --max-length 2048 --budget-seconds 300 --json sft-verify.json
```

`--data` 只從 train.jsonl 前 64 個樣本或 CPT 視窗抽樣長度與監督量。若要求超過 64 個樣本，讀取上限會跟著增加。需有相符 tokenizer，資料完整性請另用 prepare 檢查。此取樣可能受資料排序影響。可用 `--examples`、`--max-length`、`--chunk-size` 和 `--token-budget` 調整工作量。預算有限時優先降低長度或樣本數，保留至少五步測量。

正式選型可用 `kai plan cpt --goal throughput`，搭配真實資料目錄、視窗與預算。Plan 另有 `--benchmark-cache DIR`，會在實機暖機與相容性檢查通過後才重用計時。`kai verify` 每次都實測。


只測真正 saved-activation offload（使用同一個 no-recompute control）：

```bash
./kai verify cpt --kai --focus combo --parallelism single \
  --activation-checkpointing off --activation-offload on --ablate activation-offload
```

若 control 本身 OOM，無法建立有效的相對比較；請縮短 context、降低 batch 或選擇可容納兩者的配置。實際 pinned payload 並不等於減少的 GPU 峰值。


### 實驗性 FP32 Hybrid CE

`fused-hybrid` 只接受 CUDA、FP32（`--mixed-precision off`）與 Liger ≥0.8.7。它在暫時的 logits tile 上呼叫公開的 Liger token CE API，立即取回該 tile 的梯度，透過 FP32 GEMM 共用一份 NTP/MTP 權重梯度；不在 backward 重算 logits。這避免每個 tile 建立完整 dW 暫存，但 Liger token CE 本身可能有同步及呼叫成本，因此不保證速度或整步 VRAM 改善，也不改變既有預設。

```bash
./kai verify cpt --kai --model Qwen/Qwen3.5-0.8B --mixed-precision off --parallelism fsdp2 --nproc 2 --max-length 768 --examples 8 --synthetic-shapes mixed --repeats 5 --trials streamed fused fused-deferred fused-hybrid
```

Plan 比較時明確加 `--compare-hybrid --mixed-precision off`。若實測可採用，Train 或固定 Plan 用 `--loss-backend fused-hybrid --mixed-precision off --logit-chunk-size 128`。舊 checkpoint 保持原 CE，不能在同一續訓中切換後端。
