# KAI 架構研究索引

[首頁](../../README.zh-TW.md) · [繁中架構對照](../reference/architecture-lab.zh-TW.md) · [English](../reference/architecture-lab.md)

- **Dense**：原版 Qwen3.5 文字解碼器，是全參數 CPT／SFT 的基準。
- **Loop**：預設 2B 為 L8–L11、L12–L15 各跑兩輪，共 32 次層執行；其他深度與 `--loop-layers N` 自動使用 D+N 次，沒有複製主幹權重。見[設計、訓練和測速](../reference/dual-loop.zh-TW.md)。
- **[S₀](../reference/architecture-lab.zh-TW.md#s0)、Block AttnRes、ESC、Gated Residual、N-gram PLE 與 MTP** 可獨立啟用。全新 Dense PLE 預設接輸入與核心兩側邊界（2B 即第 1、3、5 組）；完整指令見[架構對照](../reference/architecture-lab.zh-TW.md#n-gram-ple-接線)和 [MTP 說明](../reference/mtp.zh-TW.md)。

先用相同資料、底模及算力建立 Dense 對照，再看架構是否改善未見繁中題。單步訓練、存載或生成成功不等於正式 2B 品質或部署效能已獲驗證。
