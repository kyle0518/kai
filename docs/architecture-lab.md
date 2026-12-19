# 2B 架構研究手冊

[返回主線](training-stages.zh-TW.md#loop)

### 目標與完成條件

Loop Transformer 在第一段開啟，後面繼承，主線是文字全量更新；MoE 是另外的 Top-1 rsLoRA SFT 實驗。Loop 的共享訓練、評測與現有量化部署所需的展開匯出已有小型模型測試。尚未驗證正式 2B 或真實 Kaggle 裝置。

| 先看到的現象 | 下一步 | 不值得做的情況 |
|---|---|---|
| 前文已提供正確線索，模型仍在跨輪更正或多條件題出錯 | 先試固定兩輪 **Loop** | 把正確上下文補給模型就答對：先修檢索或資料。 |
| 同一底模分別學兩類任務有進步，混成一批訓練時卻互相拖累 | 先試請求層級的 **LoRA 專家**，確定分工有價值才做 FFN MoE | 用已知任務類別選專家也不如單一混訓 LoRA：不加 router。 |


### 現在可跑：三組各做一個更新步

先完成 02 的資料準備，讓 `data/sft-v2/` 有 `train.jsonl`、`validation.jsonl` 和 `manifest.json`；三組從同一版官方指令模型和資料開始。以下是 CUDA 範例，請在裝好 SFT 套件的 Bash 執行，不會自動上傳。MoE 的參數預算不同，不當成同條件的全量對照。

```bash
data=data/sft-v2
common=(--model Qwen/Qwen3.5-2B --train "$data/train.jsonl" --validation "$data/validation.jsonl"
        --device cuda --max-steps 1 --max-length 512 --gradient-accumulation 1 --seed 42)
python3 -m training.train "${common[@]}" --output runs/arch-dense-smoke
python3 -m training.train "${common[@]}" --architecture loop \
  --architecture-layers 8,9,10,11 --loop-repeats 2 --output runs/arch-loop-smoke
python3 -m training.train "${common[@]}" --method rslora --architecture moe \
  --architecture-layers 11 --moe-experts 2 --output runs/arch-moe-smoke
```

每組都應有有限 loss、有效監督 tokens 和可重載的 `checkpoint.pt`。保留整個訓練目錄；全量模型由 `run.json` 和 `summary.json` 追蹤架構及完整性，MoE 另讀 `adapter/kai_architecture.json`。續跑要保持相同架構、設定與程式版本。

```bash
python3 -m evaluation.sft --device cuda --full-run runs/arch-loop-smoke --output runs/arch-loop-eval
python3 -m evaluation.sft --device cuda --adapter runs/arch-moe-smoke/adapter --output runs/arch-moe-eval
```

評估先跑原始 dense 底模，再載入候選權重。Dense 與 Loop 都比自己的 `full` 結果，不是只停用同一模型的 adapter。評測 Loop 時兩組都關閉生成快取，只比品質，部署速度要另測實際 GGUF。[Kaggle CLI 啟動方式](kaggle-cli.md#4-loop-和-moe)

### 共同起點、資料與對照

1. 鎖定模型 revision、tokenizer、模板、manifest 和評估版本。用同一底模各自跑全量 dense、直接重複和阻尼初始化。若做 CPT，第一段就要選定各自的架構，不能跨架構續接。
2. 訓練做兩個分組：**可驗證的狀態更新／多條件題**與**自然對話／一般指令**。前者保留 `family_id`、`messages`、事件順序和可獨立重算的真值，設計只有一步與需要多步的對例；後者保留經人工審核的繁中示範。目前 MoE 原型直接使用已審核的 SFT 資料，不要求 `task_type`。若後續實作有監督的 router，另存該欄位做標籤，不拼進使用者提示。兩組都保留普通對話回放，防止只會專項；與 00／04 題、變體和封存答案隔離。
3. 先在 **PyTorch（CPU 小型配置）** 做等價、梯度和存檔測試，再用 Kaggle 與正式 2B 做 **GPU 單步**。一次只改一項。分別做「相同訓練資料和有效監督 tokens」及「相同訓練 GPU 時間」比較；推論另在相同實測延遲或運算預算下比較，不把更多算力誤作架構進步。用同一評分規則逐題看回歸。

### 05A Loop Transformer：共享中段四層，再算一輪

**要證明。** 多一次隱藏狀態更新能修正多步錯誤，而且不是單純多花時間的效果。不要把 DeltaNet 沿序列更新 recurrent state，誤當成 Loop 在同一 token 上重用層。

1. **擴張執行順序，不複製權重。** 依[官方 2B 固定配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)，文字主幹 24 層，18 個 Gated DeltaNet、6 個 full attention。零起算先重跑 **8–11**：`0–7 → 8–11 → 8–11 → 12–23`。共 28 次層運算，沒有多一份 block 權重；這不是延遲必為 `28/24` 的意思。原版和 Loop 都從 `use_cache=False` 的固定輸入開始。
2. **分離訓練與部署快取。** 共享版本用 `use_cache=False`，維持相同位置、mask 和 RoPE。匯出時才複製重跑的層，記錄 `schedule`，並為每次執行分配獨立的 `layer_idx`，避免混用 KV、DeltaNet 卷積或 recurrent state。固定提示的展開前後 logits 相對 RMS 差異須在 `1e-5` 內；測試另以 HF 重載檢查完整前綴和「prefill＋最後一個 token」的下一步 logits。預設 2B 會多儲存 228,877,280 個參數，並非免費加深。
3. **穩定起點。** `--loop-init damped` 只在初始模型將 `out_proj` 或 `o_proj` 及 MLP 的 `down_proj` 除以總輪數。第一次更新起即放開這些參數，不重複縮放；所有輪次梯度回到同一份參數。用 `--loop-init repeat` 做無縮放對照。這是受殘差子步啟發的初始化，不是論文的原樣重現。
4. **驗收。** 逐題看多條件正確率、首次出錯輪次、答對變答錯和一般聊天退步；同時報首字延遲、生成速度及 cache／峰值記憶體。若原版花相同時間做較長或多次的有效解碼就能追平，留原版。參考 [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)、[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) 與 [There Is No Free Loop](https://arxiv.org/html/2610.42030v1)；論文結果不是 Kai 2B 的實測值。

### 05B MoE：先驗證任務分工，再替換部分 FFN

**要證明。** 多個專家在相同資料與合理成本下能保住兩類任務的品質，不能只看模型總參數變多。

1. **E1：後續補上低成本的 LoRA 專家對照。** 在同一 2B 文字模型比較混訓 rank 16，對照兩個任務各 rank 8（總可訓練參數近似相同）及每次啟用量對齊的混訓 rank 8。先由已知任務標籤選一個 adapter 當診斷上限，再改成讀提示的請求層級 router；部署時沒有題型標籤。測單類、混合與未見題型，記錄錯選成本和 fallback 混訓模型的效果。標籤上限沒贏就暫停。
2. **E2：已可跑小規模 dense → sparse。** 先只換一層 FFN（如第 11 層）；等價測試與單步通過，再擴到 8–11。每層把原 SwiGLU FFN 完整複製成兩份 expert，只新增 Top-1 router，attention / DeltaNet 不變。以「expert 權重完全複製、被選 expert 的輸出係數為 1」核對 logits 和原版一致。依 2B 的 `d=2048`、`ffn=6144` 及三組投影，一層多約 `37.75M` FFN 參數；四層多 `150.99M`（僅 BF16 權重約 `288 MiB`，未計 router、梯度、optimizer 與其他暫存）。**每 token 只算一個 expert，不代表只需載入一份權重。** 兩個 expert 都選 Top-2 會兩個都算，不是這條稀疏試驗。
3. **讓 router 有可學訊號。** 完全相同的 expert 不會自然分工。現有實作會訓練 `kai_router`，並在各 expert 的 `gate_proj`、`up_proj`、`down_proj` 加 LoRA（兩專家、四層、rank 16 約增加 `3.15M` 可訓練 expert 參數，router 另計）。以 straight-through 的選中機率提供梯度，前向選中權重仍為 1；加 `0.01` 倍有效 token 的負載均衡損失。不要把 hard argmax 本身視為可微。第一版不丟 token、日誌記各 expert 負載；任務標籤暖身、固定容量和 overflow 屬後續。參考 [Sparse Upcycling](https://arxiv.org/abs/2212.05055)。
4. **驗收。** 納入每個 expert 的負載比例、路由熵、分組正確率、峰值顯存與有效 tokens/s。只落在單一 expert、兩組加總沒贏 E1、或 dispatch 讓延遲超標，就不擴到四個 expert。GPU 通過後才處理 TPU 上的動態分流與 shape／編譯限制，不把現有 TPU SFT 相容性當作 MoE 已支援。

### 交付與部署門檻

- 先分開做 A0、Loop-only、MoE-only；兩者都可重現且守住 04 才做 Loop＋MoE，和最佳單項比較。每組保留原始 checkpoint 來源、執行順序／路由設定、測試、資料與成本表。
- 全量 Loop：`python3 -m training.export_cpu --full-run runs/arch-loop-smoke --llama-dir runs/llama.cpp --output runs/cpu-loop`，見 [05 量化部署](training-stages.zh-TW.md#cpu)。另開的 Loop／MoE adapter 不支援這條匯出路徑。[架構筆記](architecture.md)定義 2B 的對照和部署門檻；[原版 ARM 成績](baseline.md)不能代替 Loop 成品實測。
