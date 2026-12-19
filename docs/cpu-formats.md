# 2B GGUF 的 CPU 格式比較

[原版 2B 的 ARM 實測](baseline.md) · [Kai 成品的匯出與驗收](training-stages.zh-TW.md#cpu)

比較相同 2B checkpoint 的 Q4_0 與 Q8_0：使用同一次匯出、同一版 llama.cpp 和同一台 CPU。不要拿不同來源或不同訓練版本的檔案作純量化比較。現在的歷史數字只支援[原版 2B Q4_K_M 基準](baseline.md)，不能當成以下兩個 Kai 格式的成績。

```bash
# export_cpu 先以 --compare-q8 產生同一 checkpoint 的兩個格式。
python3 -m evaluation.cpu_formats --bin runs/llama.cpp/build/bin --threads 2 \
  --fixed 256 64 3 --fixed 8064 64 3 --memory \
  Q4_0=runs/cpu-2b/kai-q4_0.gguf Q8_0=runs/cpu-2b/kai-q8_0.gguf \
  > runs/cpu-2b/format-comparison.jsonl
```

- 固定長度分開報預填、生成和程序峰值 RSS。合成標記題只供效能和查找診斷，不代表模型的對話品質。
- 真實對話用 `--history` 與 `--questions` 帶入固定的測試用歷史與問題。兩份 JSON 分別用 `[使用者文字, 回覆文字]` 及 `[問題文字, 生成上限]` 的陣列。分開量首次首字與使用快取的追問；保留空回答原樣。
- 回答品質以相同 [Kai Chat 題庫](evaluation.md) 對兩份 GGUF 逐題比較，另保存量化檔 SHA-256、硬體、執行參數及工具版本。沒有達到品質或延遲要求，就保留已驗收的版本。
