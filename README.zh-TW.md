# Kai · 台灣繁體中文對話模型訓練

[English](README.md) · **繁體中文**

在一般 NVIDIA GPU 容器裡訓練 Qwen3.5-2B 的文字模型，用 CPU 跑最後的 GGUF。預設更新全部文字參數，不動視覺分支或 MTP；dense 是基準，Loop、RL、QAT 都是選配。倉庫不含語料或訓練好的 Kai 權重。

<a id="start"></a>
## 先讓容器完成一個真實更新步

需要 **Linux、Python 3.12、pip、可用的 CUDA 版 PyTorch**，以及一個能持久保存資料的掛載目錄。下面假設掛在 `/mnt/kai`。不需 Kaggle 帳號、Notebook 或 TPU 套件。

**已在 GPU 容器裡**：切到 Kai 專案根目錄，依序執行：

```bash
export HF_HOME=/mnt/kai/hf
./kai setup                         # 安裝固定版本套件，保留容器原有 PyTorch
./kai doctor                        # 查 CUDA、可用顯存、套件及小型反向傳播
./kai smoke --output /mnt/kai/runs/smoke
```

<details><summary>要自己從 Docker 啟動？</summary>

先在主機選定含 Python 3.12 和 CUDA PyTorch 的映像，並確認主機已支援 NVIDIA 容器。將 `CUDA_PYTORCH_IMAGE` 設為實際映像名稱與標籤，在 Kai checkout 內執行：

```bash
mkdir -p "$HOME/kai-work"
docker run --rm -it --gpus '"device=0"' --shm-size=4g \
  -v "$PWD:/kai:ro" -v "$HOME/kai-work:/mnt/kai" -w /kai \
  "${CUDA_PYTORCH_IMAGE:?請先設定 CUDA PyTorch image:tag}" bash
```

停止後資料、模型快取、checkpoint 仍在主機的 `~/kai-work`。用 `--rm` 重建時需重新執行 setup；也可在自己的映像建置時安裝。已分配 GPU 的租用容器不需再啟 Docker。Codespaces 預設只供 CPU 開發。

</details>

**怎麼判斷有跑對？** `smoke` 預設下載固定版本的 2B 模型，以短示範對話做一步全量 SFT。`summary.json` 應有 `step=1`、監督 token 大於零、有限的驗證 loss；`run.json` 的可訓練與總參數數應相等。這不是正式資料，也不代表長序列能放進顯存。已有模型與 tokenizer 可傳 `--model /mnt/kai/models/qwen`；離線執行再設 `HF_HUB_OFFLINE=1`。離線安裝需備齊相依 wheels，使用 `./kai setup --wheelhouse /mnt/kai/wheels`。

### 單卡、雙卡分層，還是真正多卡並行？

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | `CUDA_VISIBLE_DEVICES=0 ./kai train sft …` |
| 單卡放不下，兩張合起來才夠 | `CUDA_VISIBLE_DEVICES=0,1 ./kai train sft …`：預設全量訓練把模型按層切在兩張卡上，**不是 DDP** |
| 每張卡都放得下，希望增加吞吐 | `./kai train sft --nproc N …`：單機 PyTorch DDP/NCCL，N 個 rank 各自吃不同資料，再同步梯度。**不合併顯存** |

```bash
CUDA_VISIBLE_DEVICES=0,1 ./kai train sft --nproc 2 --data /mnt/kai/data/sft \
  --output /mnt/kai/runs/sft-ddp --batch-size 1 --gradient-accumulation 4 --max-steps 100
```

還沒有正式資料？先用 `CUDA_VISIBLE_DEVICES=0,1 ./kai smoke --nproc 2 --output /mnt/kai/runs/smoke-ddp`，兩個 rank 會用示範資料共同更新一步。

- **實際 batch** 是卡數 × 每卡 batch × 累積步數，上例是 8 筆，最後一批可不足 8 筆。要和單卡做同 batch 對照，可把單卡的梯度累積改成 8。
- **看是否真有用到多卡**：`run.json` 記錄 `hardware.backend=nccl` 與 `signature.world_size`；`metrics.jsonl` 記錄各 rank 的監督 token 數、各卡峰值顯存。只有 rank 0 寫 checkpoint。續跑時保留相同卡數和訓練設定。
- **適用階段**：CPT、SFT、QAT；RL 仍能使用原本的全量雙卡分層，但不支援 DDP，實驗性 MoE 也不支援 DDP。不用自行啟動 torchrun；已有 launcher 才使用 `torchrun --standalone --nproc-per-node=2 ./kai train sft --ddp …`，不要再加 `--nproc`。
- 先用真實長度跑兩步查看峰值顯存與 tokens/s。完整 2B CUDA 性能、實體多卡 NCCL 尚未實測，不會因顯存不足自動改用 LoRA。

<a id="cpt"></a>
## 01 · CPT：讓模型熟悉台灣繁中正文

**資料**：每個 UTF-8 TXT 放一本書或一篇文章，不用合併；不同來源至少兩組。每個檔名需唯一。把你有訓練許可的檔案放在 `/mnt/kai/private/books/`，填入實際來源／版本／授權：

```bash
D=/mnt/kai
RIGHTS='改成你的資料來源、版本與訓練許可'
./kai clean --input "$D/private/books" --output "$D/data/books.jsonl" --manifest "$D/data/books-clean.json"
./kai prepare cpt --input "$D/data/books.jsonl" --license "$RIGHTS" --output "$D/data/cpt"
./kai train cpt --data "$D/data/cpt" --dry-run
./kai train cpt --data "$D/data/cpt" --output "$D/runs/cpt" \
  --max-length 512 --batch-size 1 --gradient-accumulation 4 --max-steps 100
```

`clean` 去除頁碼等非正文段落，請抽查丟棄原因。已有 JSONL 可跳過清洗：每行含 `doc_id`、`text`；同一本書分章時都給相同的 `family_id`，避免混進驗證集。100 步是示例上限，不表示整批資料已訓練完；請以實際 tokens 與獨立驗證為準。

<a id="sft"></a>
## 02 · SFT：用示範教模型怎麼回答

**資料**：每行一段審閱過的對話；只計算最後一個助理回答的 loss。
```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
D=/mnt/kai
./kai prepare sft --input "$D/private/dialogues.jsonl" --reviewed \
  --license '改成實際來源、版本、許可' --output "$D/data/sft"
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 512 --gradient-accumulation 4 --max-steps 100
```

**建議先做直接 SFT 對照**：省略 `--init-full` 並選另一個新的輸出目錄。同樣資料與預算下，若接 CPT 沒有改善，就保留較簡單的方案。

**同階段續跑不是換階段**：用同一版程式、相同底模、切分、架構、超參數和父模型，改用新輸出目錄；傳上一輪的 `checkpoint.pt`，不是整個目錄。步數是**絕對上限**。如果已用完 1 個 epoch，也要提高 `--epochs`。例如接續上面的 SFT：

```bash
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 512 --gradient-accumulation 4 \
  --max-steps 200 --epochs 2
```

保留 `run.json`、`summary.json`、`metrics.jsonl` 和 `checkpoint.pt`。舊版程式製作的 checkpoint 可能因原始碼簽章不同而無法精確續跑，請用當時的 checkout 完成該階段。全量 2B checkpoint 約 7 GiB；原子替換需要容得下兩份，再另外預留模型快取空間。

<a id="rl"></a>
## 03 · RL：只獎勵可以驗證的答案

每行使用 `prompt`、`answer`，相關題型共用 `family_id`。從已完成的 SFT 權重開始：

```bash
./kai prepare rl --input "$D/private/rl.jsonl" --license '實際來源及許可' --output "$D/data/rl"
./kai train rl --data "$D/data/rl" --init-full "$D/runs/sft" --output "$D/runs/rl" --max-steps 20
```

一組抽樣全對或全錯不會更新；`no_signal` 不算完成訓練。看未見題是否優於 SFT，而不是只看訓練獎勵。

<a id="qat"></a>
## 04 · QAT：補回 4-bit 量化損失

沿用已審核的 SFT 對話切分。下例接 SFT；要接 RL 就換成它的完整 run 目錄：

```bash
./kai train qat --data "$D/data/sft" --init-full "$D/runs/sft" --output "$D/runs/qat" --max-steps 20
```

<a id="cpu"></a>
## 05 · 評估與 CPU 匯出

```bash
./kai eval --device cuda --full-run "$D/runs/sft" --output "$D/runs/eval-sft"
# 在備妥指定版本 llama.cpp、轉換所需 Python 套件與 CPU 工具的環境中：
./kai export --full-run "$D/runs/sft" --llama-dir /path/to/llama.cpp --output "$D/runs/gguf" --bench
```

QAT 與父權重應用**同一量化配方**匯出並比較。詳見[建置 llama.cpp、安裝轉換器及執行 CPU 驗收](docs/kaggle-manual.zh-TW.md#cpu)；這些 CPU 工具不是 GPU 訓練的必要條件。

<a id="loop"></a>
**Loop 實驗**：在第一階段加 `--architecture loop`，後續 `--init-full` 自動繼承。預設共享第 8–11 層並重複兩次，24 層權重做 28 次層運算。應與 dense 用相同資料量、以及相同部署成本分別比較。[架構細節](docs/architecture-lab.md)

<a id="edit"></a>
**延伸閱讀**：[局部權重編輯（adapter）](docs/kaggle-manual.zh-TW.md#edit) · [訓練路線圖](ROADMAP.md) · [可選 Kaggle／TPU 工作流程](docs/kaggle-manual.zh-TW.md)。使用自製或已取得許可的語料，不要提交私人文本、模型權重或憑證。第三方模型和工具保有各自授權；此專案未附整體授權條款。
