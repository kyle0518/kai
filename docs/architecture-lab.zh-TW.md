# 2B 架構研究手冊

[首頁](../README.zh-TW.md) · [English](architecture-lab.md) · **繁體中文** · [返回主線](training-stages.zh-TW.md#loop)

**[DualLoop：規劃器現在的預設架構](dual-loop.zh-TW.md)**


### 目標與完成條件

Lai 的 Loop Transformer 架構 LoopRes 在第一段以 `--architecture loopres` 開啟，SFT 用 `--init-full` 繼承。它走全量 CPT/SFT 與未量化評估；小型 CPU 模型已驗證交接、重載與生成，正式 Qwen3.5-2B 品質仍待驗證。MoE 是另一路 Top-1 rsLoRA SFT 實驗。

| 先看到的現象 | 下一步 | 不值得做的情況 |
|---|---|---|
| 前文已提供正確線索，模型仍在跨輪更正或多條件題出錯 | 固定配置 **LoopRes** | 補給模型正確上下文就答對：先修檢索或資料。 |
| 同一底模分別學兩類任務有進步，混成一批訓練時卻互相拖累 | 先試請求層級的 **LoRA 專家**，確定分工有價值才做 FFN MoE | 用已知任務類別選專家也不如單一混訓 LoRA：不加 router。 |


<a id="dense"></a>
### Dense 基線（選用）

只在需要非循環基線時，用與快速上手相同的正文和固定版 Qwen3.5-2B 指令模型跑下面的指令。這不是 Lai 快速上手的主線。

```bash
./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture dense --data data/cpt --output runs/cpt-dense --epochs 1
```

### 個別做一個更新步

先完成 02 的資料準備，使 `data/sft-v2/` 有 `train.jsonl`、`validation.jsonl` 和 `manifest.json`。以下是個別的 CUDA 單步範例，不要求並行訓練多組。

```bash
data=data/sft-v2
common=(--train "$data/train.jsonl" --validation "$data/validation.jsonl"
        --device cuda --max-steps 1 --max-length 512 --gradient-accumulation 1 --seed 42)
base=(--model Qwen/Qwen3.5-2B)
python3 -m training.train "${common[@]}" "${base[@]}" --architecture dense --output runs/arch-dense-smoke
python3 -m training.train "${common[@]}" "${base[@]}" --architecture loopres --output runs/arch-loopres-smoke
python3 -m training.train "${common[@]}" --model Qwen/Qwen3.5-2B --method rslora --architecture moe \
  --architecture-layers 11 --moe-experts 2 --output runs/arch-moe-smoke
```

每組都應有有限 loss、有效監督 tokens 和可重載的 `checkpoint.pt`。保留整個訓練目錄；全量模型由 `run.json` 和 `summary.json` 追蹤架構及完整性，MoE 另讀 `adapter/lai_architecture.json`。續跑要保持相同架構、設定與程式版本。

```bash
python3 -m evaluation.sft --device cuda --full-run runs/arch-loopres-smoke --output runs/arch-loopres-eval
python3 -m evaluation.sft --device cuda --adapter runs/arch-moe-smoke/adapter --output runs/arch-moe-eval
```

LoopRes 的配對評估會讀回全量權重，與原始底模使用同一份評估集，兩組預設都開啟生成快取。這不是部署速度測試。見 [Kaggle CLI](kaggle-cli.md#4-loopres-和-moe)。

### 共同起點、資料與對照

1. 鎖定模型 revision、tokenizer、模板、manifest 和評估版本。若先做 CPT，第一段就選定 LoopRes；不能跨架構續接。
2. 訓練做兩個分組：**可驗證的狀態更新／多條件題**與**自然對話／一般指令**。前者保留 `family_id`、`messages`、事件順序和可獨立重算的真值，設計只有一步與需要多步的對例；後者保留經人工審核的繁中示範。目前 MoE 原型直接使用已審核的 SFT 資料，不要求 `task_type`。若後續實作有監督的 router，另存該欄位做標籤，不拼進使用者提示。兩組都保留普通對話回放，防止只會專項；與 00／04 題、變體和封存答案隔離。
3. 先在 **PyTorch（CPU 小型配置）** 做等價、梯度和存檔測試，再用 Kaggle 與正式 2B 做 **GPU 單步**。一次只改一項。分別做「相同訓練資料和有效監督 tokens」及「相同訓練 GPU 時間」比較；推論另在相同實測延遲或運算預算下比較，不把更多算力誤作架構進步。用同一評分規則逐題看回歸。

<a id="loopres-design"></a>
### 05A LoopRes：跨輪殘差注意力

**為什麼是 6／12／6？** [論文表 7](https://arxiv.org/html/2611.31094v3#A1)在 24 層 Qwen3.5-2B-Base 上把首尾各留 1/4，中間 1/2 跑三次。0 起算是第 0–5 層、核心第 6–17 層、尾段第 18–23 層。核心再分成 A（6–11）和 B（12–17），各六層。它們是殘差讀取的區塊，不是 Qwen 的「3 層 Gated DeltaNet＋1 層完整注意力」週期。重跑跨度 12 是 4 的倍數，所以換輪時不會打亂層型順序。共 24 個實體層、48 次層運算。

**殘差怎麼接？** 每個核心子層把前段輸出、上一輪的 A/B、本輪已完成的區塊和目前區塊中已累加的輸出作為加權來源。以第二輪 B 為例，它直接讀前段、第一輪 A/B、第二輪 A；它的第一個 Attention 算完後，B 自己的部分和才加入。第三輪讀第二輪，但不直接讀第一輪（`W=1`）。最後讀出加權混合前段、第 2 輪和第 3 輪的 A/B，再送到尾段；不是第四輪。見 [LoopRes §2.4](https://arxiv.org/html/2611.31094v3#S2.SS4)。

訓練仍用 `use_cache=False`。未量化生成則為 48 次邏輯訪問分別保留歷史：12 份 KV、36 份卷積與遞迴狀態。首輪處理完整 prompt，之後只執行新增 token；跨輪殘差仍是同一 token 內的讀取。支援 CPU／CUDA 全量 CPT/SFT；CUDA 可在迴圈之外雙卡切分。CPT/SFT 可選用[遞迴 MTP](mtp.zh-TW.md)。暫不支援 TPU、RL 或量化匯出。品質用未見繁中、多條件推理與多輪更正實測。

### 05B MoE：先驗證任務分工，再替換部分 FFN

**要證明。** 多個專家在相同資料與合理成本下能保住兩類任務的品質，不能只看模型總參數變多。

1. **E1：後續補上低成本的 LoRA 專家對照。** 在同一 2B 文字模型比較混訓 rank 16，對照兩個任務各 rank 8（總可訓練參數近似相同）及每次啟用量對齊的混訓 rank 8。先由已知任務標籤選一個 adapter 當診斷上限，再改成讀提示的請求層級 router；部署時沒有題型標籤。測單類、混合與未見題型，記錄錯選成本和 fallback 混訓模型的效果。標籤上限沒贏就暫停。
2. **E2：已可跑小規模 dense → sparse。** 先只換一層 FFN（如第 11 層）；等價測試與單步通過，再擴到 8–11。每層把原 SwiGLU FFN 完整複製成兩份 expert，只新增 Top-1 router，attention / DeltaNet 不變。以「expert 權重完全複製、被選 expert 的輸出係數為 1」核對 logits 和原版一致。依 2B 的 `d=2048`、`ffn=6144` 及三組投影，一層多約 `37.75M` FFN 參數；四層多 `150.99M`（僅 BF16 權重約 `288 MiB`，未計 router、梯度、optimizer 與其他暫存）。**每 token 只算一個 expert，不代表只需載入一份權重。** 兩個 expert 都選 Top-2 會兩個都算，不是這條稀疏試驗。
3. **讓 router 有可學訊號。** 完全相同的 expert 不會自然分工。現有實作會訓練 `lai_router`，並在各 expert 的 `gate_proj`、`up_proj`、`down_proj` 加 LoRA（兩專家、四層、rank 16 約增加 `3.15M` 可訓練 expert 參數，router 另計）。以 straight-through 的選中機率提供梯度，前向選中權重仍為 1；加 `0.01` 倍有效 token 的負載均衡損失。不要把 hard argmax 本身視為可微。第一版不丟 token、日誌記各 expert 負載；任務標籤暖身、固定容量和 overflow 屬後續。參考 [Sparse Upcycling](https://arxiv.org/abs/2212.05055)。
4. **驗收。** 納入每個 expert 的負載比例、路由熵、分組正確率、峰值顯存與有效 tokens/s。只落在單一 expert、兩組加總沒贏 E1、或 dispatch 讓延遲超標，就不擴到四個 expert。GPU 通過後才處理 TPU 上的動態分流與 shape／編譯限制，不把現有 TPU SFT 相容性當作 MoE 已支援。

### 交付與部署門檻

- 先分開做 A0、Loop-only、MoE-only；兩者都可重現且守住 04 才做 Loop＋MoE，和最佳單項比較。每組保留原始 checkpoint 來源、執行順序／路由設定、測試、資料與成本表。
- LoopRes 暫不支援 RL 或量化匯出。先驗收未量化權重的品質與存載，後續再處理量化部署。
