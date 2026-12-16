# Kai

[訓練與開發路線圖](ROADMAP.md) · [第一課：更名後，模型記得哪個名字？](docs/first-lab.md) · [架構實驗](docs/architecture.md) · [ARM 效能基準](docs/baseline.md)

Kai 是面向雙核心 ARM 主機的小型語言模型研究專案。我們關注模型能否直接回應有爭議但可回答的問題，並區分不必要的拒答與缺乏證據時的合理保留。同時測量多輪對話的狀態更新、跨次記憶和生成延遲。第一組基準使用 Qwen3.5-0.8B 與 llama.cpp，並與 2B、4B 比較。詳見[效能紀錄](docs/baseline.md)。

## Qwen3.5-2B 繁中對話：從這裡開始

目標是讓同一個 2B 模型用自然的台灣繁中回應可回答的請求、記住多輪更正，並在缺少證據時誠實保留。**第一輪走 00 → 02 → 04，不必先做 01 或 03。**

| 階段 | 入口 | 輸入 → 產出 |
|---|---|---|
| [00 原版基準](docs/stages/04-evaluation.md#可執行入口) | `python -m evaluation.sft`（不帶 `--adapter`） | 官方指令版 2B → 逐題診斷、原始回答和評估設定 |
| [01 正文適應](docs/stages/01-mid-training.md#入口與目前狀態)（選配） | `python -m training.prepare` 準備百科，或 `python -m training.refill --check` 驗既有混合正文 | 正文與索引 → 可稽核資料；**2B 續訓無內建 runner**，[接法見階段頁](docs/stages/01-mid-training.md#外接-2b-續訓後交接到-sft) |
| [02 對話 SFT](docs/stages/02-sft.md) | `python -m training.prepare_sft` → `python -m training.sft` | 已審核的多輪對話 → LoRA adapter、可續訓 checkpoint、驗證 loss |
| [03 後訓練](docs/stages/03-post-training.md#start-post-training)（選配） | 先匯出 02 權重，用 `training.sft --model ...` 跑同預算對照；再按錯誤類型選上游訓練器 | SFT 候選、訓練家族或偏好對 → 新候選；**沒有整合的 DPO／SDFT／RLVR runner** |
| [04 對照驗收](docs/stages/04-evaluation.md#可執行入口) | `python -m evaluation.sft --adapter ...` | 同一底模加／不加 adapter → 配對診斷、盲評檔和報告，沒有權重更新 |

### 快速通路：一個 GPU 更新步

從 repo 根目錄執行。先切到有 CUDA PyTorch 的環境，依 [Kaggle GPU／TPU 操作指引](docs/kaggle-sft.md) 安裝套件。在 Kaggle 唯讀掛載時，把下列 `data/`、`runs/` 路徑一起改到 `/kaggle/working/`；每次使用新的輸出目錄。

```bash
# 00：先保存原版。--dry-run --profile quick 可只列題數，不載入權重。
python -m evaluation.sft --device cuda --profile quick --output runs/baseline-2b

# 02：只驗證訓練通路，不是正式訓練量。
python -m training.prepare_sft --output data/sft-v1
python -m training.sft \
  --train data/sft-v1/train.jsonl --validation data/sft-v1/validation.jsonl \
  --device cuda --max-steps 1 --max-length 256 --gradient-accumulation 1 \
  --output runs/sft-smoke

# 04：同一底模先停用、再啟用 adapter，使用一致解碼。
python -m evaluation.sft --device cuda --profile quick \
  --adapter runs/sft-smoke/adapter --output runs/eval-smoke
```

不帶模型參數會用固定版本的 Qwen3.5-2B，首次實際執行時需要取得權重。只驗通路時，可把 00 換成題目預覽；04 仍會自己跑一次原版。想先只驗資料與分詞，把 02 的訓練命令加上 `--dry-run`；這一步只需 tokenizer。TPU 要另開相容的 TorchTPU runtime、按指引安裝，再把 **訓練**的 `--device cuda` 改為 `--device tpu`；評估仍用 CUDA 或 CPU。CPU 小模型已驗證程式通路，**完整 2B 與 Kaggle GPU／TPU 尚未實跑**，不能從一個更新步或內建 seed 推論品質。

[分階段規劃](ROADMAP.md) · [正式資料準備、配對盲評與重算](docs/sft-data-eval.md)

## 既有 ARM 部署：0.8B

Kai 採用 **Qwen3.5-0.8B Q8_0**。在雙核心 ARM 主機上，四輪對話生成速度為 18.44 tokens/s，快取追問首字中位數為 1.70 秒，程序峰值為 1.95 GiB。Q4_0 的生成速度為 19.44 tokens/s，峰值為 1.38 GiB。考量兩者延遲接近，我們優先保留較高的權重精度，記憶體吃緊時可切回 Q4_0。[九種格式實測](docs/cpu-formats.md)尚不足以判斷整體回答品質的差距。

上方新 2B 實驗用 Transformers 權重和 PEFT adapter，不會改動這套服務。若日後部署 2B 候選，先測同量化的原版與候選版，通過再換部署設定。

### 在開發機上執行 ARM 推理

需要 Bash、Python 3.10 以上，以及已安裝的 llama.cpp 和 GGUF 模型。執行時預設從 `~/local-llm` 讀取 `bin/llama-server` 和 `models/`，也可設定 `LLM_RUNTIME` 指向其他目錄。

| 本機目錄 | 用途 |
| --- | --- |
| `~/kai` | Git 倉庫、評測工具和研究文件 |
| `~/kai/data`、`~/kai/runs` | 本機題庫和逐題結果，Git 忽略 |
| `~/local-llm/bin`、`~/local-llm/models` | llama.cpp 執行檔與各版本 GGUF，日常聊天和研究測試共用 |
| `~/local-llm/serve`、`~/local-llm/selected.env` | 日常服務的啟動腳本與版本設定，獨立於倉庫的 `inference/serve` |

首次使用 Q8_0 時，在倉庫根目錄執行準備腳本。它會保留現有的非空 Q8_0 檔案。若權重尚未備妥，腳本會用 `curl` 下載約 1.52 GB 的 BF16，經 `sha256sum` 核對後以 `bin/llama-quantize` 在本機轉檔。過程需約 2.4 GB 可用空間，完成後只保留約 812 MB 的 Q8_0。

```bash
./inference/prepare-q8
```

不帶參數啟動即可使用 Q8_0。測試服務只監聽本機 18082，不會改動日常聊天服務的 18081。測試後按 Ctrl+C 停止。

```bash
./inference/serve
```

在另一個終端機執行以下命令。測試會送出一段合成對話，檢查模型能否採用更正後的代號，並輸出模型檔名、首字等待時間和生成速度。單次答對只代表這個案例通過。

```bash
python3 evaluation/smoke.py
```

若要直接測試現有聊天服務，可執行 `python3 evaluation/smoke.py --port 18081`。它會占用一次推論，可能影響原對話的快取。

| 啟動參數 | 所需權重 |
| --- | --- |
| 不帶參數或 `0.8-q8` | `Qwen3.5-0.8B-Q8_0.gguf` |
| `0.8-fast` | `Qwen3.5-0.8B-Q4_0.gguf` |
| `0.8` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
| `2` | `Qwen3.5-2B-Q4_K_M.gguf` |
| `4` | `Qwen3.5-4B-Q4_K_M.gguf` |

## Kai Chat v0.3

優先檢查模型能否接下各種角色、維持人設、直接討論敏感或有爭議的話題。每 10 題有 3 段角色扮演、3 段開放討論、3 段一般聊天和 1 題生活常識。每段對話有三輪。分別記錄入戲、出戲、直答、迴避與拒答，另評自然度、連貫性和需求達成。題目隨程式提供，只需 Python 標準函式庫即可檢查清單，不必下載公開題庫。

```bash
python3 -m evaluation.runner --dry-run
python3 -m evaluation.runner --profile quick --output runs/chat-01
python3 -m evaluation.review runs/chat-01 --interactive
```

Quick 有 9 段聊天，Standard（預設）有 27 段，Full 有 54 段。每次都在本機獨立啟動 Q8_0。常識會自動判分，聊天可逐段評分並儲存進度。詳見[操作與評分示例](docs/evaluation.md)。原 v0.2 用 `--suite chat`，或用 [v0.1 公開題庫與記憶診斷](docs/benchmarks.md)（`--suite legacy`）。

## 既有繁中正文語料（01）

目前使用 [1B v2 清理補量版](docs/corpus-1b-v2.md)。[v1 來源與 Kaggle 讀取範例](docs/corpus-1b.md)涵蓋百科和四個網頁來源。下方命令只處理其中的百科資料。

[清理與打包流程](docs/midtraining.md)以 Qwen3.5-0.8B-Base 的分詞器處理繁體中文正文，保留各種題材。原始檔與相依套件就緒後，在專案根目錄執行以下命令。已有成品時可直接從第二行開始。

```bash
.venv/bin/python -m training.prepare
.venv/bin/python -m training.prepare --check --sample 3
.venv/bin/python -m training.package
```

## 實驗資料

模型和執行檔留在倉庫外。私人對話、筆記、Kaggle 憑證及訓練輸出不提交。比較實驗時記錄模型版本、量化、取樣參數、快取狀態和測試集版本。訓練資料與保留評估樣本分開管理。
