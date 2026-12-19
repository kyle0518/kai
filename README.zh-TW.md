# Kai

**用 NVIDIA GPU 訓練台灣繁體中文小模型，再用 CPU 執行。**

[English](README.md) · **繁體中文**

Kai 以 Qwen3.5-2B 的文字模型為基礎，可用自己的文章做繁中續訓，或用審閱過的對話做微調。從資料清理、訓練、評估到匯出 llama.cpp 用的 GGUF，都能用同一個命令列入口完成。倉庫提供工具，不含訓練好的 Kai 權重或語料。

## 快速上手

在有 **NVIDIA GPU 的 Linux** 上，啟用已安裝 CUDA 版 PyTorch 的 Python 3.12 環境。進入專案根目錄後執行：

```bash
./kai setup
./kai doctor
CUDA_VISIBLE_DEVICES=0 ./kai smoke --output runs/first-step
```

首次執行會下載固定版本的底模，用少量示範對話完成一次 SFT 更新。`runs/first-step/summary.json` 出現 `step: 1` 即可；重跑時請換新的輸出目錄。

## 文件

- [資料格式與準備](docs/data-formats.md)：多本 TXT、正文 JSONL、對話和可驗證問答。
- [訓練階段與匯出](docs/training-stages.zh-TW.md)：CPT、SFT、RL、QAT、評估、續跑與 CPU GGUF。
- [多卡訓練](docs/multi-gpu.md)：選擇雙卡分層或 DDP 資料並行。
- [開發路線圖](ROADMAP.md) · [版本異動](CHANGELOG.md) · [架構實驗](docs/architecture-lab.md)

用 `./kai --help` 查看入口，或用 `./kai train sft --help` 查看單一階段的選項。請使用有訓練許可的資料；第三方模型與工具各自適用原授權，本專案目前未附整體授權條款。
