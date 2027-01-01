# Qwen3.5 架構對照

[首頁](../../README.zh-TW.md) · [English](architecture-lab.md) · **繁體中文** · [Loop](dual-loop.zh-TW.md)

## 依 Qwen3.5 深度選層

KAI 以[官方 Qwen3.5](https://huggingface.co/collections/Qwen/qwen35) 的文字主幹做全參數訓練。表中 8 種尺寸的原始指令權重都已鎖定版本。0.8B、2B、4B、9B 和 35B-A3B 也可加上 `-Base`。規劃時可以離線建立這些模型的形狀。請使用原始權重，預量化 FP8、GPTQ、GGUF 和視覺訓練不在此支援範圍。MoE 會保留路由器與所有專家，規劃顯存時須計入全部參數。內部的 `dense` 設定表示單次通過原始主幹，MoE 仍為 MoE。

```bash
./kai plan cpt --model Qwen/Qwen3.5-4B --loop --ple --gated-residual --mtp
```

下表的層號從 0 開始。每四層為一組。預設 Loop 取中間兩個**四層核心**（共 8 層），剩餘組數無法均分時選較前面的區間。`--loop-layers N` 可調整新模型的中央寬度：N 必須是 4 的倍數且至少 8，並在核心前後各保留至少一個完整四層組。執行順序仍為 A→A→B→B，維持兩個獨立閘門；N 含奇數個組時，B 多分一組。第二次快取接在全部實體層之後，因此深度 D、寬度 N 的模型有 D+N 次邏輯層執行與快取槽。

全新 Dense 配置的 PLE 改在三個段落邊界寫回：L0、核心起點 S、核心結束 S+N，且每個位置只在首次執行後注入。預設 Dense 位置因此為 24 層的 0／8／16、32 層的 0／12／20、64 層的 0／28／36。可用從 1 起算的 `--ple-groups` 覆寫，例如 4B 預設等同 `--ple-groups 1,4,6`。續訓沿用已保存的架構區間與 PLE 索引，不會把舊索引移到新預設；舊有家族配置保持不變。

| Qwen3.5 | 層數 | Loop A | Loop B | PLE | Loop 執行層次數 |
| --- | ---: | --- | --- | --- | ---: |
| 0.8B / 2B | 24 | 8–11 | 12–15 | 0, 8, 16 | 32 |
| 4B / 9B | 32 | 12–15 | 16–19 | 0, 12, 20 | 40 |
| 35B-A3B | 40 | 16–19 | 20–23 | 0, 12, 28 | 48 |
| 122B-A10B | 48 | 20–23 | 24–27 | 0, 16, 32 | 56 |
| 397B-A17B | 60 | 24–27 | 28–31 | 0, 20, 40 | 68 |
| 27B | 64 | 28–31 | 32–35 | 0, 28, 36 | 72 |

例如 `--model Qwen/Qwen3.5-4B --loop --loop-layers 16 --ple` 會選 A=L8–L15、B=L16–L23，全新 PLE 位置為 L0／L8／L24，共 48 次邏輯層執行。表格展示的是預設 N=8，使用者不需要依尺寸手工維護選層表。

## 先選一個要驗證的改動

| 選項 | 改了什麼 | 旗標 |
| --- | --- | --- |
| Dense | 原版 Qwen3.5 文字解碼器，更新所有參數。 | 不加 `--loop` |
| Loop | 中間兩個可變長度核心各跑兩輪（預設共 8 層），兩個寫回閘門以零起步。 | `--loop`；可加 `--loop-layers N` |
| S₀ | 每個 Gated DeltaNet 層各有一份可訓練的初始記憶，從零開始，與主幹一起更新。 | `--s0` |
| LastKV | Full Attention 共用最後一層的歷史 KV，最近一個完整區塊保留各層的混合閘門。 | `--lastkv-chunk-size N` |
| Block AttnRes | 每四層讀取前面各組的更新，以零初始化閘門加回殘差。 | `--block-attnres` |
| ESC | 各層首次執行前，用獨立的零初始化係數加回正規化後的輸入 embedding。 | `--esc` |
| Gated Residual | Attention／DeltaNet 與 MLP 的殘差增加閘門，初始化不改變原輸出。 | `--gated-residual` |
| N-gram PLE | 共享一組精確 bigram/trigram 表。各位置有自己的寫回，預設按深度分布。 | `--ple`；可加 `--ple-groups 1,3,5` |
| 遞迴 MTP | 用原本的共享模組預測後面的 token；預設每次 optimizer 更新從 1–2 步抽一次。 | `--mtp`；可加 `--mtp-min-depth 2 --mtp-max-depth 3` |

基礎架構只有 Dense 和 Loop。其餘是獨立開關，先比較單項，再根據結果測組合。如果補上正確前文就能解題，先修資料或檢索，不必先加模型深度。

## LastKV

LastKV 是 `--kai` 整套架構的一部分。CPT 與 SFT 的 Plan、Verify 和 Train 預設以每塊 256 個解碼器輸入 token 運行這套架構。可用 `--lastkv-chunk-size N` 覆寫大小或單獨研究 LastKV。若未指定架構旗標則維持 Dense。新訓練、續訓和 CPT 轉 SFT 都要沿用相同的區塊大小。

KAI 採用 [LastKV 作者的 reusekv 方法](https://zefancai.com/en/blog/lastkv/)。目前區塊照常做各層的因果注意力。上一個完整區塊會混合本層與最後一層的 KV，每層每個 KV 頭有一個可訓練閘門，兩者初始各占一半。更早的區塊只讀最後一層已套用 RoPE 的 K 和對應的 V。Gated DeltaNet 的卷積尾端和遞迴狀態依執行順序分開保存，梯度會穿過區塊邊界。不同樣本的歷史彼此隔離。打包資料會分段執行，請勿強制使用原生 VarLen 核心。評估及生成時，每列獨立排除遮罩標記的 padding token（包含左側 padding），避免污染 LastKV／GDN 狀態。可用 `./kai smoke --kai --optimizer mix`（Notebook 使用 `%kai smoke --kai --optimizer mix`）執行完整架構的一次優化器更新並跨越真實 LastKV 區塊邊界；只有 LastKV 閘門確實更新才算通過，但不代表模型品質已獲驗證。

以單卡、每層 KV 大小相同、剛好填滿區塊為例，令 F 為 Full Attention 的執行次數、T 為總長度、C 為區塊大小。推論快取從 `F × T` 降至 `T + (F − 1) × C` 份 KV。正在填的區塊另有各層的局部 KV。此式不含 GDN、權重、跨卡副本和訓練反向傳播所需的中間張量。長上下文仍需讀取所有歷史位置。

先用[限時驗證](../guides/verify.zh-TW.md#lastkv)量測成本，再用相同訓練資料、token 數和驗證集比較長文後段的 loss 及跨區塊檢索能力。現有快取適用於 KAI 的 PyTorch 評估，尚未支援推測解碼回退、原生 ARM 引擎或標準 GGUF 匯出。

## S0

`--s0` 參考 [S₀ Tuning](https://arxiv.org/abs/2604.01168) 的初始狀態設計。原論文凍結主幹，KAI 在全參數 CPT 或 SFT 同時更新主幹和各層的 `linear_attn.kai_s0`。預設關閉。每個 Gated DeltaNet 實體層增加一個形狀為「V 頭數 × K 頭維度 × V 頭維度」的矩陣。初值為零，卷積和全注意力的初始化維持原樣。

每個獨立訓練視窗或新對話從相同的已學權重起步。Loop 兩輪共用起始值，各自更新快取。續接快取時直接使用先前的狀態，沒有額外的逐 token 矩陣運算。重新開啟對話不會帶入上次的聊天內容。

| 模型 | 實體層數（GDN） | 新增參數 | BF16 權重 | FP32 權重 |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 18 | 4,718,592 | 9 MiB | 18 MiB |
| 4B | 24 | 12,582,912 | 24 MiB | 48 MiB |

可單獨使用或搭配 Loop。續訓須保留相同開關。CPT 轉 SFT 時保留 `--s0` 可繼承初始矩陣，新增開關從零開始，省略會移除。支援 CPU／CUDA 全參數訓練與 PyTorch 推論，尚未支援 TPU、QAT、RL、原生 ARM 引擎及標準 GGUF 匯出。繁中對話品質需另行評估。

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora --s0
```

## Block AttnRes

`--block-attnres` 是 KAI 參考 [Attention Residuals](https://arxiv.org/abs/2603.15031) 設計的輕量版。保留原始殘差，僅在 L4、L8、L12 等每組起點第一次執行前讀取，層號從零起算。每個 token 的來源包括原始 embedding 與先前每四層的淨更新（組末輸出減去組首輸入）。Loop 重訪不讀寫，核心後的邊界使用閘門合併後的結果。加回結果後才做 ESC。

每個邊界各有一個查詢向量 q 和一個純量 g。對每個來源 s 計算 `q · RMSNorm(s)`，沿深度做 softmax，再把原始來源的加權和乘上 `tanh(g)` 加回主幹。兩個參數都從零開始，第一步先學閘門，之後才學查詢。0.8B 有 5 個邊界、5,125 個參數，4B 有 7 個邊界、17,927 個參數。讀取需要暫存當次前向的更新，不增加跨 token 的 KV 或 DeltaNet 快取槽。

可在 CPU／CUDA 全參數 CPT、SFT、PyTorch 評估與測速使用。續訓保留原開關。CPT 轉 SFT 時保留開關可繼承權重，新增開關從零開始，省略會移除。雙卡切層使用 `--parallelism mp`，目前不支援 MP pipeline、QAT、RL 或標準 GGUF 匯出。

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora --block-attnres
```

## ESC

`--esc` 重用原始 token embedding，每次前向只做一次無可訓練權重的 RMSNorm。實體層 i 首次執行前，更新 `h = h + α[i] × RMSNorm(embedding)`。Loop 第二輪跳過這一步。PLE 保留自己的動態閘門，在指定層執行後寫回詞組資訊。

`model.kai_esc` 的係數從零開始，0.8B 增加 24 個參數，4B 增加 32 個。續訓必須沿用原開關。從 CPT 用 `--init-full` 轉 SFT 時，保留 `--esc` 可繼承係數，新增會從零開始，省略會移除。

先在 0.8B 固定繁中資料、種子、訓練 token 數及評估題，跑 Dense、`--esc`、`--ple` 和 `--esc --ple` 四組。比較未見對話題的品質、驗證損失和相同上下文長度下的解碼速度。

在 `./kai eval --full-run …` 加上 `--probe-writes`，會用第一題的第一輪提示另外量一次，將各層 ESC 係數、ESC 寫入的均方根值及各位置 PLE 寫入的均方根值存到 `full/writes.json`。這項診斷不計入生成時間，單題的數值只能用來檢查訊號。

目前支援 CPU／CUDA 全參數 CPT、SFT 和 PyTorch 評估。雙卡切層請用 `--parallelism mp`。尚未支援 MP pipeline、QAT、RL 或標準 GGUF 匯出。量化 4B 的 CPU 速度需要在支援 ESC 的推論引擎上另測。

## 做可比較的對照

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-dense
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --output runs/cpt-dualloop
./kai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

固定 tokenizer、底模版本、資料切分、長度、優化器與 GPU 時間。記錄有效監督 tokens、峰值顯存、生成延遲及未見繁中題的品質。單步冒煙測試只能確認能存檔和重載，不代表提升品質。

## N-gram PLE 接線

沿用 Qwen tokenizer，只從訓練集統計相鄰 token。每組是三個 DeltaNet 加一個全注意力層。以 2B 的預設寬度為例，接在 **L0／L8／L16** 後（零起算），即第 1、3、5 組的第一個 DeltaNet。Loop 第 3 組在第一次跑完 L8 後注入，重訪不再注入。自訂寬度時，中間位置跟著實際序列化核心邊界移動；加寬核心內部的讀取器也只在首次訪問注入。兩張 262,144 × 64 的表加上三組獨立閘門和寫回，共新增 **35,127,296** 個參數；權重 BF16 67 MiB／FP32 134 MiB，不含索引、優化器及梯度。

```bash
./kai plan cpt --loop --ple --data data/cpt
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --ple --output runs/cpt-ple
```

checkpoint 內含查表索引與表的尺寸。已訓練的 65,536 列舊表在續跑或跨階段繼承時，仍保留原尺寸和 L3／L11／L19 接點。續跑保持組別不變；下一個 SFT 階段可繼承。`--resume` 與同類型階段轉移省略 `--loop-layers` 時會沿用確切的舊核心區間；明確要求不同寬度會被拒絕，不會靜默把舊閘門套到新邊界。評估會復原保存的 PLE 與 Loop 配置，預設保留生成快取。CUDA 分層使用序列 MP。各階段與硬體限制見[訓練階段](../guides/training-stages.zh-TW.md)與 [MTP](mtp.zh-TW.md)。
