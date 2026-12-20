# DualLoop：雙迴圈訓練、解碼與測速

[回 README](../README.zh-TW.md) · [English](dual-loop.md)

## 執行順序

層號從 0 起算。L0–L7 → A（L8–L11）第一輪 → A 第二輪 → 閘門 A → B（L12–L15）第一輪 → B 第二輪 → 閘門 B → L16–L23。兩個四層核心各包含 3 個 Gated DeltaNet 和 1 個全注意力。L15 只出現兩次。

原本每層的殘差保留；每組以首輪 x、次輪 y 的差 Δ=y−x 做局部寫回：x + tanh(a+b⊙RMSNorm(Δ))⊙Δ。RMSNorm 沒有額外的權重。a、b 逐通道且從零起跑，因此未訓練、相同權重且沒有非有限值時回到 Dense 輸出。訓練一律跑完兩輪，沒有閘門提前退出、全深度注意力或額外的詞彙投影。解碼第二輪用虛擬槽 24–27、28–31，不能與第一輪共用 GDN 狀態或 KV。固定尺寸下多 6 個 GDN 狀態和 2 個全注意力 KV 槽；不是總顯存等比例成長。

## 主要入口

    ./lai doctor --architecture dualloop
    ./lai plan cpt --architecture dualloop
    ./lai train cpt --model Qwen/Qwen3.5-2B --architecture dualloop \
      --data data/cpt --output runs/dual-cpt
    ./lai train sft --init-full runs/dual-cpt --data data/sft --output runs/dual-sft
    ./lai eval --full-run runs/dual-sft --output runs/dual-eval

本機 --resume 請保留原 --architecture dualloop、精度與其他訓練旗標；不同架構不能合併 optimizer。舊 LoopRes 不會自動變成 DualLoop。已完成的 Dense CPT 可明確指定 --architecture dualloop 做新的 SFT（沿用文字權重、初始化閘門與 optimizer；不是續跑）。用舊程式建的存檔，仍應保留原始 Git 版本。支援浮點／混合精度全量 CPT/SFT、DDP/FSDP2、序列 MP、MP pipeline、快取推論與評估；沒有修改 llama.cpp 的運算器，不能用標準 GGUF、QAT、RL 或 TPU 路徑來代替。

## GPU 差距怎麼測

    ./lai bench-forward --device cuda --architecture dualloop
    ./lai bench-generate --device cuda --architecture dualloop
    ./lai bench-train --device cuda --architecture dualloop --baseline-architecture dense \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-speed.json
    CUDA_VISIBLE_DEVICES=0,1 ./lai bench-train --device cuda \
      --architecture dualloop --baseline-architecture dualloop \
      --baseline-parallelism mp --parallelism mp-pipeline \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-mp-speed.json

指定同一 revision、精度、GDN 核心、長度、batch 及累積。前向和生成使用相同的底層權重，訓練測速在同樣合成 microbatch 上依序跑兩組完整 optimizer update，報告暖機後的有效 token/s、step 時間與各 GPU 峰值。它不是正式語料吞吐，也不是品質測試。若要比較 serial 與 pipeline，兩邊必須都選 DualLoop 以隔離變因。

專用 MP pipeline 分開排程前段、後段與 GPU0 共用的輸出 head，最多保留兩個 microbatch 的 decoder 活化。每個四層核心含閘門都在同卡，兩輪不新增跨卡折返。這個排程不是保證更快；兩卡負載、PCIe、核心與序列長度都會影響結果。32 次層執行，相對 Dense +33.3%，不代表每步延遲或顯存也加 33.3%。公開測試的 CPU 小模型與 GPU 的實際結果不可混用。
