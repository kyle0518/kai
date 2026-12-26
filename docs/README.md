# KAI 文件 · Documentation

[繁中首頁](../README.zh-TW.md) · [English home](../README.md) · [開發導覽](development/codebase.zh-TW.md) · [Codebase map](development/codebase.md)

## 開始訓練 · Start a run

| 工作 | 繁體中文 | English |
| --- | --- | --- |
| 安裝與檢查 GPU | [環境設定](guides/environment.zh-TW.md) · [CUDA 加速](attention.zh-TW.md) | [Setup](guides/environment.md) · [CUDA kernels](attention.md) |
| 準備資料 | [資料格式](data-formats.zh-TW.md) · [SFT Studio](sft-studio.zh-TW.md) | [Data formats](data-formats.md) |
| 選擇訓練配置 | [多卡策略](guides/multi-gpu.zh-TW.md) · [限時消融實驗](guides/verify.zh-TW.md) | [Multi-GPU](guides/multi-gpu.md) · [Verify](reference/cli-reference.md#verify) |
| 執行與續跑 | [訓練階段](guides/training-stages.zh-TW.md) · [備份與時限](guides/time-limits.zh-TW.md) | [Stages](guides/training-stages.md) · [Backups and resume](guides/time-limits.md) |
| 監控與驗證 | [W&B](guides/wandb.zh-TW.md) · [多資料集驗證](reference/validation.zh-TW.md) | [W&B](guides/wandb.md) · [Validation](reference/validation.md) |
| 比較模型 | [跨階段評估](research/stages/04-evaluation.zh-TW.md) · [對話評測](research/sft-data-eval.md) | [Evaluation](research/stages/04-evaluation.md) · [Paired review](guides/paired-evaluation.md) |

## 參考資料 · Reference

- [指令與參數](reference/cli-reference.zh-TW.md) · [CLI reference](reference/cli-reference.md)
- [模型架構](reference/architecture-lab.zh-TW.md) · [Model architecture](reference/architecture-lab.md)
- [Loop 設計](reference/dual-loop.zh-TW.md) · [Dual Loop](reference/dual-loop.md) · [多詞預測](reference/mtp.zh-TW.md) · [MTP](reference/mtp.md)
- [最佳化器與學習率](reference/optimizers.zh-TW.md) · [Optimizers](reference/optimizers.md)
- [變長批次](reference/variable-length.zh-TW.md) · [Packing](reference/variable-length.md) · [變長 GDN](reference/varlen-gdn.zh-TW.md) · [Native GDN](reference/varlen-gdn.md)

## 開發與回歸 · Development

- [程式入口與修改流程](development/codebase.zh-TW.md) · [Codebase map and tests](development/codebase.md)
- [訓練步驟分析](development/training-profiler.zh-TW.md) · [CPU 預取](development/data-prefetch.zh-TW.md) · [測速快取](development/benchmark-cache.md)
- [大規模 Packing](development/scalable-packing.md) · [Packed attention](development/varlen-attention.md)
- [Checkpoint 續跑矩陣](development/resume-matrix.md) · [Recorded results](development/resume-matrix-results.md)

## 研究與歷史紀錄 · Research

這些紀錄綁定各自的實驗版本。查目前預設值請用 `./kai <command> --help`。

- [研究路線](../ROADMAP.md) · [Roadmap](../ROADMAP.en.md) · [架構研究](research/architecture.md) · [訓練決策](research/training-decisions.md)
- [01 Mid-training](research/stages/01-mid-training.md) · [02 SFT](research/stages/02-sft.md) · [03 Post-training](research/stages/03-post-training.md) · [評測題庫](research/benchmarks.md)
- [維基語料](research/midtraining.md) · [十億 tokens v1](research/corpus-1b.md) · [十億 tokens v2](research/corpus-1b-v2.md)
