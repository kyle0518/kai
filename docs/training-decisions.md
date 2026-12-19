# 訓練配方為什麼這樣選？

[操作入口](../README.md) · [資料與評測](sft-data-eval.md) · [架構對照](architecture-lab.md)

目標是台灣繁中對話，在一般 CPU 上可部署；不是追求訓練步數、極低位元數或最高訓練 reward。以下區分**已實作**和**可實驗**。論文的模型、語言與預算都不同，不能直接借用分數。

## 1. 同一個模型，兩條有意義的對照

權重固定 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)，不是另一份 Base。依[模型配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)和 [Transformers 的 Qwen3.5 文字類別](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5)，只載文字主幹。官方 [Qwen3 技術報告](https://arxiv.org/abs/2505.09388)是多階段訓練的參考，並非 3.5-2B 的實驗報告。

| 實驗 | 如何區分有效的改進 | 失敗時 |
|---|---|---|
| SFT 與 CPT → SFT | 相同示範、種子、模板及相同 SFT 監督 token，另記 CPT 成本；再做等總算力對照 | 捨棄 CPT，保留直接 SFT |
| SFT、繼續 SFT 與 RLOO | 從同一 SFT 出發，同題源、同等 GPU 秒數；比較未見題精確率、截斷與聊天盲評 | 回到 SFT，先修正題目或驗證器 |
| PTQ、QAT → PTQ 與 Q8_0 | 同一父權重、同一量化器 SHA、同一主機、同一解碼設定，分離量化與訓練效果 | 保留較好的 PTQ 或 Q8_0 |
| Loop 與 dense | 同資料、同模型；既比同更新量，也比同延遲或同 FLOPs | 若得不償失，不換架構 |

**CPT。** 此處是指令模型的領域續訓，不是從零預訓練。[Replay on Demand](https://arxiv.org/abs/2609.40089)提醒不要只看適應新資料的能力，也要看舊能力遺忘。因此用新文章驗證 loss 加固定聊天與一般能力回歸共同決定。現行程式用獨立文章與固定切分，沒有冒稱實作論文的動態重播。用 `--validation-windows` 限制驗證成本時請固定資料順序，正式驗收要涵蓋不同來源。

**全量更新。** 預設 `--method full`。FP32 主權重、FP32 梯度與 [PyTorch Adafactor](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Adafactor.html) 的分解二階統計，不存 Adam 的兩份全尺寸 moments。`foreach=False` 限制 optimizer 暫存。`--learning-rate` 是相對步長上限，不能與 AdamW 的絕對步長直接比較。CPT／SFT／RL／QAT 起始值分別為 `3e-4 / 2e-4 / 2e-5 / 5e-5`，不是品質最優保證。

預設只用一張卡。明確加 `--split-model` 才啟用單程序分層，而不是資料並行；隱藏狀態跨卡保留梯度，末層結果回到第 0 卡共用詞嵌入和輸出權重。分層使用前兩張可見 GPU，可用 `CUDA_VISIBLE_DEVICES` 選卡。兩張卡並非同時處理兩批資料，不承諾加速。T4 使用 FP16 autocast 與動態 loss scaling；Ampere 以上使用 BF16。模型置於訓練模式時開 activation checkpointing。不論 dense 或 Loop，缺少任一實體參數的梯度就中止。SFT 只算末輪回答的詞表 logits；累積時依總監督 token 數正規化。

<a id="memory"></a>
### 2B 配置預檢（不是顯存實測）

用固定 `config.json` 在 PyTorch `meta` 裝置建立 `Qwen3_5ForCausalLM`，不下載權重。24 個實體層共有 **1,881,825,088** 個獨立參數。共用的輸入／輸出矩陣只算一次，迴圈重跑也不增加訓練參數。`training.full.plan` 枚舉連續切點，使兩張卡中較高的一張預估占用最低。

| 裝置 | 配置 | 權重＋梯度＋分解狀態 | 最大單一更新暫存 | 合計下限 |
|---|---|---:|---:|---:|
| GPU 0 | 共用輸入／輸出、0–4 層、最後 norm | 5.935 GiB | 1.895 GiB | 7.829 GiB |
| GPU 1 | 5–23 層 | 8.093 GiB | 0.047 GiB | 8.140 GiB |
| 單卡對照 | 完整模型 | 14.028 GiB | 1.895 GiB | 15.923 GiB |

上述為 FP32 權重及梯度每參數 8 bytes，加上各矩陣列／行統計、一維向量未分解的統計，以及最大單一矩陣的 FP32 update。未計入啟動值、logits、反向、量化代理、CUDA 和碎片；必須讀真實 `metrics.jsonl` 的 `peak_allocated_per_gpu`，再看系統剩餘空間。全量 checkpoint 約 7 GiB，原子替換期間約需兩倍空間，另需預留原模型下載與環境空間。舊的 [rsLoRA](https://arxiv.org/abs/2312.03732) 只在明確指定 `--method rslora` 時使用。

## 2. 有正解才做 RLVR

[RLOO](https://arxiv.org/abs/2402.14740) 是策略梯度，**不是 DPO 或 PPO**。每次對一個 prompt 串行取樣 `G` 個完整回答，取樣與計分都用同一份策略；不套截斷取樣分佈，不重用上一輪的 rollout。令 `Aᵢ = rᵢ − mean(rⱼ, j ≠ i)`，最小化：

```text
− (1/G) Σᵢ Aᵢ Σₜ log πθ(yᵢₜ | x, yᵢ,<t)
```

不按個別回答長度除，也不按組內標準差縮放；[Dr. GRPO 分析](https://arxiv.org/abs/2503.20783)討論了相關偏差。[DAPO](https://arxiv.org/abs/2503.14476)的動態取樣啟發我們記錄全同分組：它們沒有學習訊號，不執行 optimizer 更新。這不是完整 DAPO。若要跨步重用樣本，需另外處理策略漂移，參考 [RFPO 的偏差分析](https://arxiv.org/abs/2611.38446)。

現行版本沒有外部 reward model、critic、KL reference 或工具執行。答案僅去首尾空白後比對、必須正常結束；沒有解析任意程式碼，不能拿來評自由作文。先看 `exact`、`ended`、有效組比例與未見題，再用完全獨立的聊天評估檢查偏移。小步數、低學習率與可回退 checkpoint 是成本控制，不是防止過擬合的保證。

## 3. 從 CPU 量化器倒推訓練

[Reasoning-QAT](https://arxiv.org/abs/2601.14888)研究了 PTQ 起點與蒸餾；[QUASAR](https://arxiv.org/abs/2608.13966)分析了浮點與離散空間的落差。這裡採用較省資源的**decoder 投影 fake quant＋末輪交叉熵**，不載入第二份教師。未實作其完整蒸餾或重建演算法。像 [E8-QAT](https://arxiv.org/abs/2610.27699) 的格點碼本不等於可直接給目標 CPU 使用的 GGUF，暫不做為出貨配方。

1. `training.qat` 模擬 [GGML 固定版本的 Q4_0 參考量化](https://github.com/ggml-org/llama.cpp/blob/e2dd959dea2a65f86019e6e99ad0c593d58eded1/ggml/src/ggml-quants.c)：先轉 F16，以每列連續 32 個權重分組，取第一個絕對最大值的帶號值除以 −8，整數範圍 −8 至 7，儲存尺度為 F16。反向用直通梯度。這和「凍結一個 4-bit 模型、另外加浮點 adapter」不同。
2. 全量模式在每次前向模擬線性投影，反向用 STE；儲存未取整的 FP32 主權重，不儲存代理權重。部署讀取全量 checkpoint，先展開 Loop 並檢查固定提示的前後 logits，再使用 [官方轉換器](https://github.com/ggml-org/llama.cpp/blob/e2dd959dea2a65f86019e6e99ad0c593d58eded1/conversion/qwen.py) 的 `--no-mtp` 轉文字 GGUF，最後用 `llama-quantize --pure --token-embedding-type Q8_0 --output-tensor-type Q8_0`。投影順序、硬體算術、不對齊矩陣與輸出頭仍可能造成差異，必須測真檔。
3. `export.json` 是相容性記錄，不是品質結論。`bench-*.json` 分開量 prompt processing 與逐 token 生成，不是完整聊天延遲。在目標機用 `llama-cli` 重跑封存題並記錄首字、RSS 與吞吐；保留 Q8_0 和原始 checkpoint 供回退。

## 4. 架構與局部編輯的界線

[How to Loop Your Transformer](https://arxiv.org/abs/2610.40325)比較了固定參數與固定算力下不同的循環範圍。該工作從頭訓練的結果不能直接套到既有的 Qwen3.5。先用中段 4 層做一次額外運算；Loop 共用權重，但不同次的快取狀態不能共用。共享版本的訓練與評估禁用快取；[初始殘差阻尼](https://arxiv.org/abs/2605.23872) 是實作靈感。本專案把注意力輸出和 MLP 輸出投影各除以輪數一次，再全量更新，不等同原論文的免訓練方法。CPU 匯出將相同權重複製到各次訪問，以不同 layer index 持有快取。預設重用 8–11 層時，匯出模型會增加 228,877,280 個參數。可比較 `--loop-init repeat` 判斷阻尼效果；不假設一定改善。

[SLEA](https://arxiv.org/abs/2612.16371)強調多語編輯的正確性與局部性須分開量；[OR-Bench](https://arxiv.org/abs/2405.20947)提示正常問題遭誤拒需要獨立測量。用未見改寫與無關保留題做檢查，不以拒答總數下降作為唯一目標。針對單一業務事實或正常問題誤拒的修正，優先採可撤回的局部調整；不能把這種測試當成整體模型無副作用的證明。

## 5. 如何重現工程驗證

安裝 README 的 CPU 套件後，從 repo 根目錄執行。前兩個命令完全離線，第三個另需已建好的 Linux x86-64 llama.cpp（見 [CPU 部署](training-stages.zh-TW.md#cpu)）。測試資料都是合成的，不會用 Kaggle 帳號、配額或發布模型。

```bash
python3 -m unittest training.test_prepare_stage training.test_prepare_sft training.test_rl training.test_full
python3 -m unittest training.test_kaggle_chain
KAI_LLAMA_DIR=runs/llama.cpp python3 -m unittest training.test_qat
```

- **四段交接**：從產生的 Notebook 解出真實程式，在暫存目錄模擬掛載，將裝置改成 CPU 並替換環境預檢。先用一個無關提示讓微型 Qwen3.5 學會抽樣兩個數字，避免隨機權重幾乎不可能答對並寫出 EOS。CPT、SFT、RL 和 QAT 各更新一次；分別執行全量 Loop 與舊版 rsLoRA，檢查父 checkpoint 或 adapter 的雜湊、權重確實改變、RL 得分有差異且梯度非零。真實取樣與計分沒有替身。這驗證的是管線，不是解題能力，也未涵蓋雲端安裝、顯存或 Kaggle 服務。
- **Q4_0 數值**：把含零值與正負等幅極值的 65,536 個權重先轉 F16，比對模擬器與本機編譯的 `quantize_row_q4_0_ref` → `dequantize_row_q4_0`。容許誤差為零。沒設 `KAI_LLAMA_DIR` 會略過這個原生測試。通過只表示這些浮點輸入的參考格點一致，不表示整個量化模型與訓練代理等價。
