# 2B 架構研究手冊

[返回主線](../README.md#loop)

### 目標與完成條件

找出 2B 的瓶頸是推理深度還是任務互相干擾。Loop Transformer 測「共享同一組權重，多算一輪有沒有幫助」；Mixture-of-Experts（MoE）測「多個專家分工，是否能減少混訓退步」。先各自比較，證明有收益再組合。**現在有可跑的研究原型。** `training.sft` 和 Kaggle CLI 不加參數仍跑原始 dense，另選 `--architecture loop` 或 `--architecture moe`。Loop 固定深度且不做快取；MoE 支援 eager Top-1，不丟 token。兩者尚無 TPU 或 GGUF 支援。僅驗過 CPU 小型模型的通路，正式 2B 及 Kaggle GPU 尚需實跑。

| 先看到的現象 | 下一步 | 不值得做的情況 |
|---|---|---|
| 前文已提供正確線索，模型仍在跨輪更正或多條件題出錯 | 先試固定兩輪 **Loop** | 把正確上下文補給模型就答對：先修檢索或資料。 |
| 同一底模分別學兩類任務有進步，混成一批訓練時卻互相拖累 | 先試請求層級的 **LoRA 專家**，確定分工有價值才做 FFN MoE | 用已知任務類別選專家也不如單一混訓 LoRA：不加 router。 |


### 現在可跑：三組各做一個更新步

先完成 02 的資料準備，讓 `data/sft-v2/` 有 `train.jsonl`、`validation.jsonl` 和 `manifest.json`；三組用同一資料、同一底模、同一種子。預設為官方指令版 2B。若要從**同一份已完成的 02** 開始三組實驗，先依[合併步驟](stages/03-post-training.md#先固定-02-的權重)匯出成 `runs/stage03-start`，並在**三組訓練與兩組評估**均加 `--model runs/stage03-start`。以下是 CUDA 範例，請在裝好 SFT 套件的 Bash 執行，不會自動上傳。

```bash
data=data/sft-v2
common=(--train "$data/train.jsonl" --validation "$data/validation.jsonl"
        --device cuda --max-steps 1 --max-length 512 --gradient-accumulation 1 --seed 42)
python -m training.sft "${common[@]}" --output runs/arch-dense-smoke
python -m training.sft "${common[@]}" --architecture loop \
  --architecture-layers 8,9,10,11 --loop-repeats 2 --output runs/arch-loop-smoke
python -m training.sft "${common[@]}" --architecture moe \
  --architecture-layers 11 --moe-experts 2 --output runs/arch-moe-smoke
```

每組都應有有限 loss、有效監督 tokens 和可重載 `adapter/`。完整保留 `adapter/kai_architecture.json` 和同 run 的 `run.json`；前者讓評估正確重建架構。續跑要用**相同架構、設定和程式版本**，不可把 dense 的 checkpoint 當 Loop 或 MoE 的 checkpoint。先前提交留下的 optimizer checkpoint 要用當時的程式續跑。

```bash
python -m evaluation.sft --device cuda --adapter runs/arch-loop-smoke/adapter --output runs/arch-loop-eval
python -m evaluation.sft --device cuda --adapter runs/arch-moe-smoke/adapter --output runs/arch-moe-eval
```

評估會先跑真正的原始 dense 底模，再重載改架構並加入該 adapter；不是在同一個已改架構的模型只停用 LoRA。要比較「改架構」和「只是多訓練」，也用相同參數對 `runs/arch-dense-smoke/adapter` 跑評估，比分各自的 `adapter` 結果。Loop 的兩組都關閉生成快取，本輪先比品質，**不當作部署速度**。[Kaggle CLI 啟動方式](kaggle-cli.md#4-loop-和-moe)

### 共同起點、資料與對照

1. 從 02 通過 04 基本回歸的同一份 2B checkpoint 開始。把已驗證的 adapter 合併後另存快照，鎖定模型 revision、tokenizer、模板、資料 manifest 和評估版本。先存一份**不改架構、照現有 SFT 續練**的 A0 對照，不改目前的預設模型。
2. 訓練做兩個分組：**可驗證的狀態更新／多條件題**與**自然對話／一般指令**。前者保留 `family_id`、`messages`、事件順序和可獨立重算的真值，設計只有一步與需要多步的對例；後者保留經人工審核的繁中示範。目前 MoE 原型直接使用已審核的 SFT 資料，不要求 `task_type`。若後續實作有監督的 router，另存該欄位做標籤，不拼進使用者提示。兩組都保留普通對話回放，防止只會專項；與 00／04 題、變體和封存答案隔離。
3. 先在 **PyTorch（CPU 小型配置）** 做等價、梯度和存檔測試，再用 Kaggle 與正式 2B 做 **GPU 單步**。一次只改一項。分別做「相同訓練資料和有效監督 tokens」及「相同訓練 GPU 時間」比較；推論另在相同實測延遲或運算預算下比較，不把更多算力誤作架構進步。用同一評分規則逐題看回歸。

### 05A Loop Transformer：共享中段四層，再算一輪

**要證明。** 多一次隱藏狀態更新能修正多步錯誤，而且不是單純多花時間的效果。不要把 DeltaNet 沿序列更新 recurrent state，誤當成 Loop 在同一 token 上重用層。

1. **擴張執行順序，不複製權重。** 依[官方 2B 固定配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)，文字主幹 24 層，18 個 Gated DeltaNet、6 個 full attention。零起算先重跑 **8–11**：`0–7 → 8–11 → 8–11 → 12–23`。共 28 次層運算，沒有多一份 block 權重；這不是延遲必為 `28/24` 的意思。先寫獨立 HF wrapper，原版和 Loop 都從 `use_cache=False` 的固定輸入開始。
2. **先令一輪等價；生成快取另做。** 目前只有無快取路徑。 一輪輸出的逐位置 logits 應與原版在同一精度下容差一致。兩輪固定同一 token 的位置、mask 與 RoPE；為每個**實際執行槽位**建立獨立 cache，兩次呼叫共用權重但不共用 KV、DeltaNet 卷積緩衝或 recurrent state。快取按 28 個邏輯槽位的層型別建立，不能沿用原本 24 槽。不要改寫共用 module 的 `layer_idx` 來回切換。按 [HF 這版 Qwen 的 cache 實作](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)細查讀寫。固定同一個一輪或兩輪配置，測完整前綴與「prefill＋逐 token 餵入相同 token」的 logits 一致；加 padding、多輪、清空 cache 的測試。快取沒驗過前只做無 cache 品質檢查，不報推論加速。
3. **逐步增加可訓練部分。** 現有 Loop 用共享底模和 LoRA；第二輪殘差比例或每輪專屬的 adapter 是後續變體。先比較原版和直接重算。有收益才比較相同投影上的共用 rank 16 LoRA 與兩輪各 rank 8；兩者可訓練參數量可對齊，LoRA 的有效縮放也要固定；另外要有無 Loop 的同預算 SFT。固定一輪／兩輪先做完，不先加逐 token 動態跳過。
4. **驗收。** 逐題看多條件正確率、首次出錯輪次、答對變答錯和一般聊天退步；同時報首字延遲、生成速度及 cache／峰值記憶體。若原版花相同時間做較長或多次的有效解碼就能追平，留原版。參考 [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)、[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) 與 [There Is No Free Loop](https://arxiv.org/html/2610.42030v1)；論文結果不是 Kai 2B 的實測值。

### 05B MoE：先驗證任務分工，再替換部分 FFN

**要證明。** 多個專家在相同資料與合理成本下能保住兩類任務的品質，不能只看模型總參數變多。

1. **E1：後續補上低成本的 LoRA 專家對照。** 在同一 2B 文字模型比較混訓 rank 16，對照兩個任務各 rank 8（總可訓練參數近似相同）及每次啟用量對齊的混訓 rank 8。先由已知任務標籤選一個 adapter 當診斷上限，再改成讀提示的請求層級 router；部署時沒有題型標籤。測單類、混合與未見題型，記錄錯選成本和 fallback 混訓模型的效果。標籤上限沒贏就暫停。
2. **E2：已可跑小規模 dense → sparse。** 先只換一層 FFN（如第 11 層）；等價測試與單步通過，再擴到 8–11。每層把原 SwiGLU FFN 完整複製成兩份 expert，只新增 Top-1 router，attention / DeltaNet 不變。以「expert 權重完全複製、被選 expert 的輸出係數為 1」核對 logits 和原版一致。依 2B 的 `d=2048`、`ffn=6144` 及三組投影，一層多約 `37.75M` FFN 參數；四層多 `150.99M`（僅 BF16 權重約 `288 MiB`，未計 router、梯度、optimizer 與其他暫存）。**每 token 只算一個 expert，不代表只需載入一份權重。** 兩個 expert 都選 Top-2 會兩個都算，不是這條稀疏試驗。
3. **讓 router 有可學訊號。** 完全相同的 expert 不會自然分工。現有實作會訓練 `kai_router`，並在各 expert 的 `gate_proj`、`up_proj`、`down_proj` 加 LoRA（兩專家、四層、rank 16 約增加 `3.15M` 可訓練 expert 參數，router 另計）。以 straight-through 的選中機率提供梯度，前向選中權重仍為 1；加 `0.01` 倍有效 token 的負載均衡損失。不要把 hard argmax 本身視為可微。第一版不丟 token、日誌記各 expert 負載；任務標籤暖身、固定容量和 overflow 屬後續。參考 [Sparse Upcycling](https://arxiv.org/abs/2212.05055)。
4. **驗收。** 納入每個 expert 的負載比例、路由熵、分組正確率、峰值顯存與有效 tokens/s。只落在單一 expert、兩組加總沒贏 E1、或 dispatch 讓延遲超標，就不擴到四個 expert。GPU 通過後才處理 TPU 上的動態分流與 shape／編譯限制，不把現有 TPU SFT 相容性當作 MoE 已支援。

### 交付與部署門檻

- 先分開做 A0、Loop-only、MoE-only；兩者都可重現且守住 04 才做 Loop＋MoE，和最佳單項比較。每組保留原始 checkpoint 來源、執行順序／路由設定、測試、資料與成本表。
- 使用實驗 adapter 的架構描述重建模型，再接 04 同一套評分。`--model` 仍是原始架構的起點權重快照，不是已改結構的完整 checkpoint；Kaggle 打包包含兩個實驗模組。PEFT 權重需要搭配架構描述；**不可直接當現有 GGUF／llama.cpp 已支援**。若 ARM 後端不支援，先把驗證過的回答蒸餾回原架構 2B，重新跑 04。既有 [架構筆記](architecture.md) 的參數與延遲數字是舊 0.8B 研究基線，不能套到 2B。
