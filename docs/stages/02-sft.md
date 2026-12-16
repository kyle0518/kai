# 02　Qwen3.5-2B 繁中對話 SFT

[路線圖](../../ROADMAP.md) · [01 語料與 mid-training](01-mid-training.md) · [03 後訓練實驗](03-post-training.md) · [04 評估](04-evaluation.md)

**可執行**：先用官方對話權重做單卡參數高效微調。這條路徑不要求先訓練 1B tokens 的正文，也不用先買教師 API。要回答的是「同一個 2B，哪一種資料或更新方式能改善台灣繁中對話？」不能拿 0.8B 與 2B 的原始能力差距當作 SFT 成果。

## 2.0　選擇訓練入口

| 要做什麼 | 入口 | 成功時會得到什麼 |
|---|---|---|
| 檢查 CLI 與資料 | `python -m training.sft --help`；準備資料後加 `--dry-run` | 只載入 tokenizer，不下載底模權重；列出兩個 split 的樣本數、監督 token 數、最長序列。 |
| 第一次在 Kaggle 更新 | [GPU smoke](../kaggle-sft.md#gpu-smoke)；TPU 改走 [TPU smoke](../kaggle-sft.md#tpu-smoke) | 一次 optimizer 更新、有限 loss、可重載的 `adapter/` 和 `checkpoint.pt`；不是品質驗收。 |
| 同設定恢復訓練 | `python -m training.sft … --resume 上次的checkpoint.pt` | 恢復 adapter、AdamW、scaler 與資料進度，沿用原設定並寫到新目錄。 |
| 正式 2B 對話 SFT | [完整 SFT 指令](../kaggle-sft.md#full-sft) | 用已審核的資料跑一整個 epoch，輸出可供 04 階段比較的 adapter。 |

`--train` 與 `--validation` 必須指向同一批 `train.jsonl` 和 `validation.jsonl`；同層需有 `manifest.json`。先 import 套件與檢查硬體，再使用 GPU/TPU 配額，不要直接從正式訓練開始。

## 2.1　模型和資料契約

- 起點是 [Qwen/Qwen3.5-2B 官方 post-trained 快照](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)，不是 Base、GGUF 或把 0.8B adapter 套到 2B。使用 [Qwen3_5ForCausalLM](https://huggingface.co/docs/transformers/model_doc/qwen3_5) 僅載入語言主幹。若改走 [01](01-mid-training.md)，先匯出可單獨載入的相同架構 safetensors 快照，保留相容 tokenizer 與聊天模板；用 `--model 本機目錄` 開新實驗，不用 `--resume` 接不同目標的 optimizer。
- [資料管線](../sft-data-eval.md) 產出同一資料夾內的 `train.jsonl`、`validation.jsonl`、`manifest.json`。先驗證檔案摘要、情境家族分組與保留題。未審核的 `candidates.jsonl` 不可直接用。超過最大長度會報出行號，不截掉答案，也不把兩段不同對話直接串起來。
- 文字模板關閉 thinking。歷史包含 system、使用者、過去 assistant 回應與最後一輪使用者；只有**末輪示範回答與 `<|im_end|>`** 計入損失。歷史回覆即使被使用者更正，也不會變成正確標籤。若要每一輪都學，先將可信回覆各自建立成前綴樣本，同家族放在同一 split。不能從驗證資料衍生新訓練樣本。
- 首輪資料目標：先審核約 1,000 筆訓練對話，建議以多輪修正、一般指令、角色扮演、可回答的爭議討論和缺資訊時的追問分層。對常被誤拒的正常問題，示範直答且附必要限制；缺依據時示範承認不知道。人審項目包括台灣用語、語法、正確性和是否真的做到要求。內附 seed 只用來測管線。

## 2.2　為什麼這樣訓練

1. **混合架構**。依[官方設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)，24 層中只有 6 層 full attention。若只調 Q/V，會跳過另外 18 層 Gated DeltaNet。這裡同時選 `q_proj,k_proj,v_proj,o_proj` 與 `in_proj_qkv,out_proj`；凍結詞嵌入、LM head、MLP 和原始權重。共 60 個投影，rank 16 時 5,013,504 個可訓練參數。用官方設定建立 meta model 計數，並非量測 Kaggle 記憶體。
2. **可測的 rank 方案**。[rsLoRA](https://arxiv.org/abs/2312.03732) 預設 `r=16, alpha=8`，縮放為 `alpha/√r = 2`；[標準 LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) 設 `r=16, alpha=32` 也是 2。兩者此時在數學上相同，用來驗證設定，不能當成兩種方法的勝負。確有容量瓶頸時，固定各自的 alpha 提到 rank 64，這才是比較兩條縮放曲線的實驗。另開相同 rank 與相同有效縮放的對照，分離容量與縮放效果。
3. **節省詞表投影**。位置 `len(prompt)-1` 負責預測回答首 token，之後一路到結束符。以每筆位置索引傳入 `logits_to_keep`，只投影回答位置和對齊用的 padding，不展開整段提示的 248,320 維 logits；padding 標籤為 `-100`。跨 micro-batch 的交叉熵先相加、再除以同一更新步的總監督 token 數，避免短答被放大。用完整 logits 手動位移的 CE 做等價測試。
4. **顯存控制**。單裝置、activation checkpointing、停用生成快取、LoRA 參數與 AdamW 狀態為 FP32。CUDA 在 Ampere 或更新架構用 BF16，較舊用 FP16 與動態 loss scaling；若 overflow 跳步，重試原批次。實驗性 TorchTPU 用 BF16 並以 64 的倍數對齊長度。官方語言主幹 1,881,825,088 個參數；16-bit 底模加上述 adapter、梯度與兩組 Adam moments 約 3.58 GiB。這是下限，不含 activation、暫存、logits 與 runtime。先看實測峰值和每千監督 tokens 的耗時，再擴大。

## 2.3　從檢查到可續跑

可先用 [Kaggle CLI 打包與提交](../kaggle-cli.md) 走單步、正式訓練或續跑。若在 Notebook 手動執行，先依 [Kaggle 安裝與單步測試](../kaggle-sft.md) 準備套件。以下是本機／可寫 checkout 的 Bash 範例；每次換新的輸出目錄。在 Kaggle 可直接使用該頁以 `/kaggle/working` 為輸出路徑的命令。

```bash
python -m training.prepare_sft --output data/sft-v1
args=(--train data/sft-v1/train.jsonl --validation data/sft-v1/validation.jsonl)
python -m training.sft "${args[@]}" --dry-run         # 只需 tokenizer
python -m unittest training.test_sft                 # 隨機小模型，離線

# GPU：用同一份資料做中斷恢復測試。max-steps 是絕對步數上限。
python -m training.sft "${args[@]}" --device cuda --output runs/pilot-1 \
  --max-length 256 --gradient-accumulation 1 --max-steps 1
python -m training.sft "${args[@]}" --device cuda --output runs/pilot-2 \
  --max-length 256 --gradient-accumulation 1 --max-steps 2 --resume runs/pilot-1/checkpoint.pt

# 完整一個 epoch：正式實驗應換成新審核過且已分組切分的資料。
python -m training.sft "${args[@]}" --device cuda --output runs/sft-01 \
  --method rslora --rank 16 --alpha 8 --learning-rate 1e-4 --epochs 1 \
  --max-length 512 --batch-size 1 --gradient-accumulation 16 --save-every 50
python -m evaluation.sft --adapter runs/sft-01/adapter --output runs/eval-01
```

若要用同一份資料續跑，請保持 `--model`、精度、資料、template、seed、batch、累積步數、方法、rank 和學習率一致；可增加 `--epochs` 或 `--max-steps`。例如 smoke 的 `--max-steps 1` 停在第 1 步，改 2 只會再更新一次。不同資料不能用 `--resume`，請看 [03 的權重銜接](03-post-training.md#start-post-training)。

`--device tpu` 另開 TorchTPU 環境，只用一個裝置，先做單步、再做續跑；不把 8 顆晶片的 HBM 視為單機共享記憶體。若環境或 operator 不支援，保留錯誤和版本，改以新 GPU run 驗證，不把 CPU 跑通當成 TPU 成功。Kaggle 斷線前將輸出保存為**私人**版本；下一個 session 可從唯讀掛載路徑讀取 checkpoint，再寫新目錄。

| 產物 | 用途 |
|---|---|
| `run.json` | 模型與資料版本、模板摘要、訓練程式摘要、參數及硬體。 |
| `metrics.jsonl` | 每次更新的 loss、梯度範數、有效監督 token、秒數、吞吐與 CUDA 峰值。首步可能含初始化，穩態另算。 |
| `checkpoint.pt` | 每個儲存點原子替換，含最新完整步的 adapter、AdamW、scaler 與實驗簽章。只讀自己可信的檔案。資料、模型、精度或更新設定改變需開新實驗。 |
| `adapter/` | PEFT safetensors、adapter 設定與 tokenizer；不含完整底模或 optimizer。換機評估要提供同一底模。 |
| `summary.json` | 本次起迄步數、監督 token、更新前後驗證 CE。續跑的「前」是載入 checkpoint 後，不是原版 2B。 |

想做 Loop 或 MoE 請改走 [05 的獨立實驗](../../README.md#05-架構變更研究選配)。不指定架構時，這一章仍跑原本的 dense 微調；不可跨架構續跑 optimizer checkpoint。

## 2.4　決策次序

| 實驗 | 控制變因 | 進階或停止條件 |
|---|---|---|
| S0 管線 | 同一 seed，先 1 步、再續到 2 步；對照一次跑 2 步 | 梯度有限且有非零更新，重載後指標可重現。若不符先修 mask、資料或存檔。 |
| S1 小樣本 | 約 32 筆刻意過擬合，保留獨立驗證集 | 近似固定輸入下訓練 CE 能下降。若不降，查 token 位移和 LoRA 掛載；這組不發版。 |
| S2 正式基線 | 原版對照 1 epoch rsLoRA；同題、同解碼 | 以 [04](04-evaluation.md) 分類驗收。CE 下降但多輪退步，就先改資料；訓練及驗證同時欠擬合才考慮 rank。 |
| S3 挑戰組 | 補錯例、改 rank、換 mid-training 起點，每次只選一項 | 先做同監督 token 預算比較，再做同 GPU 時間比較；至少重測不同 seed。無穩定增益就保留較省算力的版本。 |

以上是預先規劃的實驗，不是已取得的 2B 品質分數。只有當明確錯誤仍然存在，才按 [03](03-post-training.md) 選一個後訓練分支。
