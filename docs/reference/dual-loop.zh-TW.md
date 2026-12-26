# Loop：雙迴圈訓練、解碼與測速

[回 README](../../README.zh-TW.md) · [English](dual-loop.md)

## 執行順序

[各尺寸選層表](architecture-lab.zh-TW.md)列出計算方式。以下以 2B 且使用預設 `--loop-layers 8` 為例，層號從 0 起算。L0–L7 → A（L8–L11）第一輪 → A 第二輪 → 閘門 A → B（L12–L15）第一輪 → B 第二輪 → 閘門 B → L16–L23。兩個四層核心各包含 3 個 Gated DeltaNet 和 1 個全注意力。L15 只出現兩次。

原本每層的殘差保留；每組以首輪 x、次輪 y 的差 Δ=y−x 做局部寫回：x + tanh(a+b⊙RMSNorm(Δ))⊙Δ。RMSNorm 沒有額外的權重。a、b 逐通道且從零起跑，因此未訓練、相同權重且沒有非有限值時回到 Dense 輸出。訓練一律跑完兩輪，沒有閘門提前退出或額外的詞彙投影。若啟用 [Block AttnRes](architecture-lab.zh-TW.md#block-attnres)，下一組在邊界讀取合併後的結果。預設寬度下，解碼第二輪用虛擬槽 24–27、28–31，不能與第一輪共用 GDN 狀態或 KV；此例多 6 個 GDN 狀態和 2 個全注意力 KV 槽，不是總顯存等比例成長。

## 可調整的中央寬度

`--loop-layers N` 在讀取模型 config 後選擇全新的中央區間。N 預設為 8，必須是 4 的倍數且至少 8，並在前後各保留一個完整四層組。區間按完整組置中，平手時向輸入側偏移。A、B 是可變長度核心，不是可變數量的閘門；奇數組時 B 多分一組。執行仍為前段 → A → A → 閘門 A → B → B → 閘門 B → 後段。每個選中層跑兩次，快取依第一輪 `[D]`、第二輪 A `[N_A]`、第二輪 B `[N_B]` 累計配置，共 D+N 槽。

例如 32 層搭配 `--loop-layers 12` 會選 S=8、A=L8–L11、B=L12–L19，共 44 次執行／快取槽，全新 Dense PLE 為 L0／L8／L20。全新 Dense PLE 預設永遠使用 L0、S、S+N。保存的 checkpoint 則不同：resume、同類型階段轉移與評估都重建確切的 `architecture.layers`；省略 `--loop-layers` 即繼承舊區間，明確改寬度會被拒絕，避免舊閘門靜默套用到新邊界。保存的 PLE 索引也保留原位置與版本。

## Loop LoRA

`--loop --loop-lora` 讓 A、B 兩個核心的每一層都在第二輪使用 LoRA。預設每個核心四層，rank 8，縮放係數為 1。調整 `--loop-layers` 時，LoRA 跟著實際核心範圍移動。

| 模組 | 第二輪加入 LoRA 的投影 | 預設組數 |
| --- | --- | ---: |
| 6 層 Gated DeltaNet | `in_proj_qkv`、`out_proj` | 12 |
| 2 層全注意力 | `q_proj`、`k_proj`、`v_proj`、`o_proj` | 8 |
| 8 層 MLP | `gate_proj`、`up_proj`、`down_proj` | 24 |

每個投影各自學習一對矩陣，第一輪計算 `Wx`，第二輪計算 `Wx + B(Ax)`。DeltaNet 的 `in_proj_a`、`in_proj_b`、`in_proj_z` 不加 LoRA。MoE 的 MLP 僅套用於共享專家。主幹也會更新。A 隨機初始化，B 從零開始。新建 Loop 的閘門也從零開始，所以第一步 LoRA 梯度為零。閘門打開後 B 才能學習，接著 A 也能更新。

新建時，每層的 `input_layernorm` 和 `post_attention_layernorm` 都會複製一份給第二輪，之後兩輪分開學習。若到 SFT 才開啟，會複製 CPT 存檔的權重。每次執行只用一份 RMSNorm。注意力的 Q/K 正規化、DeltaNet 內部正規化及模型末端正規化仍共用。八層共多 16 個向量，數量與 LoRA rank 無關。

| 模型 | 層號（從 0 起算） | LoRA 參數 | 第二輪 RMSNorm 參數 | 合計新增參數 | 合計 BF16 權重 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B | L8–L15 | 1,556,480 | 16,384 | 1,572,864 | 3.00 MiB |
| 4B | L12–L19 | 3,489,792 | 40,960 | 3,530,752 | 6.73 MiB |

LoRA 沿用 Loop 的快取槽。兩輪共用 W，直接把 BA 合併到 W 會改變第一輪。現階段支援 PyTorch checkpoint，原生 CPU 量化引擎與標準 GGUF 匯出仍需另外支援。

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora
```

可用 `--loop-lora-rank R` 設定新建的 rank。續訓要保留 `--loop --loop-lora`。從 CPT 轉 SFT 時，保留開關可繼承權重，新增開關會建立新的 A、B，省略開關會捨棄 LoRA 與第二輪獨立 RMSNorm。載入既有 LoRA 時沿用保存的 rank、投影位置與 RMSNorm 配置。未標版本的 checkpoint 只有全注意力的 `o_proj`，版本 2 有整組投影，兩者都共用 RMSNorm。新建配置記錄 `loop_lora_version=3`。

## 主要入口

    ./kai doctor --loop
    ./kai plan cpt --loop
    ./kai train cpt --model Qwen/Qwen3.5-2B --loop \
      --data data/cpt --output runs/dual-cpt
    ./kai train sft --init-full runs/dual-cpt --data data/sft --output runs/dual-sft
    ./kai eval --full-run runs/dual-sft --output runs/dual-eval

本機 --resume 請保留原 --loop、精度與其他訓練旗標；不同架構不能合併 optimizer。省略 `--loop-layers` 會繼承保存寬度。已完成的 Dense CPT 可明確指定 --loop 做新的 SFT（沿用文字權重、初始化閘門與 optimizer；不是續跑）。用 --init-full 開新 SFT 時，不加 --loop 就回到 Dense 的執行方式，但沿用已訓練的文字權重；同類型轉移不能靜默改變核心寬度。支援浮點／混合精度全量 CPT/SFT、DDP/FSDP2、序列 MP、MP pipeline、未量化的 checkpoint 評估。Loop 目前不支援 QAT、RL 或 TPU。

## GPU 差距怎麼測

    ./kai bench-train --model Qwen/Qwen3.5-2B --device cuda --loop \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-speed.json
    CUDA_VISIBLE_DEVICES=0,1 ./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
      --loop --baseline-loop \
      --baseline-parallelism mp --parallelism mp-pipeline \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-mp-speed.json

指定同一 revision、精度、GDN 核心、長度、batch 及累積。訓練測速在同樣合成 microbatch 上依序跑兩組完整 optimizer update，報告暖機後的有效 token/s、step 時間與各 GPU 峰值。它不是正式語料吞吐，也不是品質測試。若要比較 serial 與 pipeline，兩邊必須都選 Loop 以隔離變因。

專用 MP pipeline 分開排程前段、後段與 GPU0 共用的輸出 head，最多保留兩個 microbatch 的 decoder 活化。每個可變長度核心含閘門都在同卡，兩輪不新增跨卡折返。這個排程不是保證更快；兩卡負載、PCIe、核心與序列長度都會影響結果。比較時兩邊需使用相同架構與寬度；`--baseline-loop` 預設繼承候選寬度，除非明確給 `--baseline-loop-layers`。預設 2B 為 32 次層執行，相對 Dense +33.3%；一般公式是 D+N，不代表每步延遲或顯存也按同比例增加。公開測試的 CPU 小模型與 GPU 的實際結果不可混用。
