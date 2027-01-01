# 優化器與學習率

[首頁](../../README.zh-TW.md) · [English](optimizers.md) · **繁體中文**

| `--optimizer` | 全量訓練 | 怎麼選 |
| --- | --- | --- |
| `adafactor` | 預設，矩陣的優化器狀態採分解儲存。 | 顯存吃緊時先用它。CPT 預設學習率上限為 `3e-4`。 |
| `muon` | 內部線性層權重用 [PyTorch 原生 Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)；詞嵌入、輸出頭、正規化、偏置等其他參數用 AdamW。 | 顯存足夠時，用相同切分與 token 預算比較。CPT 從 `2e-5` 開始，使用 PyTorch 的 `match_rms_adamw` 縮放。 |
| `adamw` | 所有參數用 AdamW，保留兩份與參數同尺寸的動量統計。 | 可作為不做狀態分解的基線。CPT 從 `2e-5` 開始。 |
| `lion` | [Lion](https://arxiv.org/abs/2302.06675) 依動量和梯度的方向更新，只保留一份與參數同尺寸的動量。 | 優化器狀態比 AdamW 小，但通常比 Adafactor 大。CPT 從 `5e-6` 開始。 |

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-muon \
  --optimizer muon --epochs 1
```

Muon 支援 CPU／CUDA 的全量 CPT、SFT、QAT。只要有一張選用的 CUDA GPU 不支援原生 BF16（例如 T4），所有卡上的 Muon 都會自動用 FP32 做 Newton–Schulz 正交化。這會增加暫存顯存，但不會改變模型正反向的混合精度。要讓模型也用 FP32，另加 `--mixed-precision off`。開啟 `--mtp` 時，也可訓練 MTP 的內部投影。Lion 支援 CPU／CUDA 上的 CPT、SFT、QAT 和 RL，不要求原生 BF16。TPU 使用 Adafactor；RL 可用 Adafactor 或 Lion。在 CUDA [分層或 DDP](../guides/multi-gpu.zh-TW.md) 下，每張卡仍要放得下各自分片或完整副本的優化器狀態。縮短上下文或減少每卡 batch 可降低 activation 顯存，但不會縮小優化器狀態。

全量 CPT／SFT 的 [FSDP2](../guides/multi-gpu.zh-TW.md) 支援四種內建優化器。Lion 在各卡分片上各自更新，不必收齊權重或動量。Adafactor 會跨卡整合因子統計；Muon 的動量仍分片，但正交化時一次要收齊一張矩陣，所以有額外通訊和暫存顯存。第三方優化器若不支援 DTensor 或沒有自己的跨分片更新，不能直接套用。

<a id="mixed-optimizer"></a>
## 混合優化器（`--optimizer mix`）

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-mix --optimizer mix
```

| 參數 | 優化器 | Weight decay | CPT 峰值 LR | SFT 峰值 LR |
| --- | --- | ---: | ---: | ---: |
| Attention、DeltaNet 線性矩陣 | Muon | 0.1 | `2e-5` | `1e-5` |
| MLP 矩陣 | Muon | 0.1 | `2e-5` | `1e-5` |
| MTP 內部線性矩陣 | Muon | 0.1 | `2e-5` | `1e-5` |
| PLE Gate、Writeback 矩陣 | Muon | 0.1 | `1e-4` | `5e-5` |
| Loop LoRA 矩陣 | Muon | 0.1 | `1e-4` | `5e-5` |
| Token Embedding、LM Head | Lion | 0 | `5e-6` | `3e-6` |
| PLE Bigram、Trigram（新初始化） | Lion | 0 | `2.5e-5` | `1.5e-5` |
| PLE Bigram、Trigram（繼承已訓練的表） | Lion | 0 | `5e-6` | `3e-6` |
| 預訓練 Norm、Bias、GDN 動力參數及其餘參數 | Lion | 0 | `5e-6` | `3e-6` |
| Loop Gate、Gated Residual、ESC、Block AttnRes | Lion | 0 | `1e-4` | `5e-5` |
| LastKV 混合 Gate 的 logit | Lion | 0 | `3e-4` | `1e-4` |
| S0 初始循環狀態 | Lion | 0 | `1e-4` | `5e-5` |
| Conv1D | Lion | 0 | `5e-6` | `3e-6` |

預設讀取 [`training/optimizer_mix.json`](../../training/optimizer_mix.json)。複製一份 JSON 後，修改每組的 `optimizer`、`weight_decay` 或各階段 `learning_rate`，並加 `--optimizer-config 路徑.json`。`ple_ngrams.trained_learning_rate` 只在 `--init-full` 繼承已有 PLE 的前一階段時使用。未設定某階段的組別 LR 時，以該階段的全域 LR 為準。另傳 `--learning-rate` 會按相對於階段預設的比例等比縮放所有組別，warmup 和 WSD 也保留組間比例。每組峰值 LR 寫入 `run.json`，續跑使用 checkpoint 裡的配置，不必保留原始 JSON。

新的混合優化器訓練預設使用第 2 版配置。零／恆等初始化的新 KAI 參數獨立分組，加快適應速度；預訓練參數（含複製的 Loop 第二次 RMSNorm）保留較保守的 LR。LastKV 的 logit 初值為零，混合比為 50/50；Lion 讓每個座標最多移動有效 LR 的總和。這些數值是可直接使用的初始配置，並非經過完整資料訓練證實的最優解。既有第 1 版 JSON 與 checkpoint 保留原始分組、LR 與順序，不會在續訓時靜默升級；以預設配置開始新階段則使用第 2 版。

`plan`、`bench-train` 也接受相同兩個旗標。未加 `--optimizer mix` 時，原有的預設不變。`mix` 裡的 Muon 組別也會自動回退到 FP32，所以 T4 不必換掉 Muon。規劃器會計入額外的暫存顯存。混合模式不支援 TPU、RL 或 FSDP CPU offload，也不會自動啟用任何模型功能。

<a id="learning-rate"></a>
## 學習率預設

| 階段 | 全量 Adafactor（相對步長上限） | 全量 AdamW／Muon | Lion |
| --- | ---: | ---: | ---: |
| CPT | `3e-4` | `2e-5` | `5e-6` |
| SFT | `2e-4` | `1e-5` | `3e-6` |
| QAT | `5e-5` | `5e-6` | `1.5e-6` |
| RL（精確答案） | `2e-5` | 不支援 | `5e-6` |

第一輪全量對話 SFT 可直接用 Adafactor 預設上限 `2e-4`。選 `--optimizer adamw` 或 `--optimizer muon` 時會自動切成 `1e-5`，兩種情況都可以不填 `--learning-rate`。不指定學習率排程時，KAI 維持設定的學習率或上限。[PyTorch 的 Adafactor](https://github.com/pytorch/pytorch/blob/v2.12.0/torch/optim/_adafactor.py#L348-L356) 還會依各張量的權重 RMS（設有下限）和內部相對步長規則縮放更新量。它的上限不能和相同數值的 AdamW 直接等同。

## 自動 Warmup-Stable-Decay（WSD）

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-lion \
  --optimizer lion --wsd
```

加 `--wsd` 就開啟 [MiniCPM](https://arxiv.org/abs/2404.06395) 提出的三階段排程。KAI 根據準備好的資料、全域批次、梯度累積、epochs 和 `--max-steps` 計算更新總數，自動安排線性暖身、維持峰值、最後 10% 的更新（向上取整）以餘弦曲線降到峰值的 10%。例如計畫更新 1,000 次，就是 55 次暖身、845 次維持、100 次衰減。Adafactor 排程調整的是學習率上限。用 `--wsd --dry-run` 預覽；每次更新會記錄階段與學習率。

檢查點保留原排程，續跑不會重做暖身或延後衰減；超過原先計畫的更新數後，維持最後的學習率。RL 開跑前只能估算更新數上限，獎勵相同而略過的批次不推進排程，所以可能在衰減完成前就跑完資料。

### 公開配方為什麼不照抄

| 參考 | 公開學習率 | 與 KAI 的差別 |
| --- | --- | --- |
| [TAIDE-LX-7B-Chat](https://huggingface.co/taide/TAIDE-LX-7B-Chat/blob/main/README.md)，AdamW | CPT `1e-4`；SFT `5e-5` | 語言目標相近，但每次更新分別約用 100 萬與 25.6 萬 tokens，不能直接拿來當小批次訓練的預設。 |
| [Llama 3.2 1B／3B 金融 CPT](https://arxiv.org/html/2512.12384#S3.SS3)，AdamW | 固定 `5e-6` | 模型大小接近的保守窄領域案例，但資料和批次不同。 |
| [Qwen2-7B-Instruct 全量 SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-full-sft.yaml) | `1e-5` | 起始值與 KAI 的 AdamW 路徑相同，但 Qwen 範例使用 warmup 和 cosine decay。 |
| [SmolLM3-3B SFT](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm3/sft/sft.yaml) | 峰值 `2e-5` | 模型大小接近，但它會從峰值衰減；KAI 的全量 AdamW／Muon 使用較低的固定值 `1e-5`。 |

## 怎麼選

- **先跑基準**：用預設 Adafactor，記下驗證 loss 和顯存峰值。Adafactor 對矩陣只存分解後的統計量；Muon 對內部線性層矩陣要保留一份完整的 momentum，其餘參數用 AdamW。
- **比較 Muon**：沿用同一組訓練／驗證切分、token 預算與批次，另開輸出目錄。不要直接複製 Adafactor 的學習率；兩種更新的尺度不同。
- **續跑**：同一個 checkpoint 要用同一版程式、優化器、學習率與資料。可增加 `--epochs` 或 `--max-steps`（後者是從原始開始計算的絕對步數上限）。要換優化器，從底模重新開始 CPT，或在進入下一訓練階段時用 `--init-full` 轉入模型權重，不延續 optimizer 狀態。
