# Kai

**Kai 是一套繁體中文語言模型訓練工具，專注於台灣用語與對話。**

[![訓練測試](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　[English](README.md) · **繁體中文**

[快速上手](#快速上手) · [操作指南](#操作指南)

預設從 **[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文字主幹**開始訓練。你可以用自己的文章讓模型熟悉特定文體，也可以用審閱過的對話教它怎麼回答。訓練後，先跟原始模型在同一組題目上比較，再匯出給 [llama.cpp](https://github.com/ggml-org/llama.cpp) 在 CPU 上執行。這個專案提供工具，不附 Kai 成品權重或語料。

![Kai 流程：準備 TXT 或 JSONL，訓練 Qwen3.5-2B，匯出供 CPU 推論的 GGUF](docs/assets/kai-workflow.svg)

## 快速上手

### 1. 安裝環境

先確認 Linux 上的 `nvidia-smi` 看得到 GPU，並安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)。下面會從零建立 Python 3.12 環境，不用先裝 PyTorch。

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
```

### 2. 準備資料

建立 `data/zh-tw/raw/`，放入至少兩份不同來源的 UTF-8 書籍或文章，一本或一篇一個 `.txt` 檔。在專案根目錄執行：

```bash
./kai clean --output data/corpus.jsonl
```

切分清理後的語料。請將 `--license` 的範例文字換成實際的資料來源、版本與訓練許可。

```bash
./kai prepare cpt --input data/corpus.jsonl --output data/cpt \
  --license '換成你的資料來源、版本和訓練許可'
```

### 3. 啟動訓練

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt --max-steps 10
```

單卡放不下模型時，請見[多卡指南](docs/multi-gpu.md)。若只是想用示範資料確認流程，可改跑 `./kai smoke --output runs/first-step`。

## 操作指南

需要手動選 CUDA 版本，或想保留既有的 PyTorch 環境？見[安裝指南](docs/environment.md)。

| 我想做什麼 | 從這裡開始 |
| --- | --- |
| 準備書籍、對話或有唯一正解的題目 | [資料格式與切分](docs/data-formats.md) |
| 選訓練階段、續跑，或驗收 CPU 上的成品 | [各階段訓練與 GGUF 匯出](docs/training-stages.zh-TW.md) |
| 單卡放不下模型，或想用多卡提高吞吐 | [雙卡分層與 DDP 的選擇](docs/multi-gpu.md) |
| 在 GPU 使用時限前備份可續跑的權重 | [限時訓練與私人備份](docs/time-limits.md) |
| 在同一批題目上比較原始模型和訓練結果 | [評估方法](docs/stages/04-evaluation.md) |

用 `./kai --help` 查看全部入口，或用 `./kai train sft --help` 查看單一階段的參數。後續規劃見[開發路線圖](ROADMAP.md)，過去異動見[變更記錄](CHANGELOG.md)。

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權，本專案目前未附整體授權條款。
