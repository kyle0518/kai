# Qwen3.5-2B 架構對照

[首頁](../README.zh-TW.md) · [English](architecture-lab.md) · **繁體中文** · [Loop](dual-loop.zh-TW.md)

## 先選一個要驗證的改動

| 選項 | 改了什麼 | 旗標 |
| --- | --- | --- |
| Dense | 原版 24 層 Qwen3.5 文字解碼器，更新所有參數。 | `--architecture dense` |
| Loop | L8–L11、L12–L15 各跑兩輪，兩個寫回閘門以零起步。 | `--architecture loop` |
| Gated Residual | Attention／DeltaNet 與 MLP 的殘差增加閘門，初始化不改變原輸出。 | `--gated-residual` |
| N-gram PLE | 共享一組精確 bigram/trigram 表。各位置有自己的寫回，預設接第 1、3、5 組。 | `--ple`；可加 `--ple-groups 1,3,5` |
| 遞迴 MTP | 用原本的共享預測模組練習多個預測距離。 | `--mtp`；可加 `--mtp-depth 3` |

基礎架構只有 Dense 和 Loop。其餘是獨立開關，先比較單項，再根據結果測組合。如果補上正確前文就能解題，先修資料或檢索，不必先加模型深度。

## 做可比較的對照

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture dense \
  --output runs/cpt-dense
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture loop \
  --output runs/cpt-dualloop
./lai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

固定 tokenizer、底模版本、資料切分、長度、優化器與 GPU 時間。記錄有效監督 tokens、峰值顯存、生成延遲及未見繁中題的品質。單步冒煙測試只能確認能存檔和重載，不代表提升品質。

## N-gram PLE 接線

沿用 Qwen tokenizer，只從訓練集統計相鄰 token。每組是三個 DeltaNet 加一個全注意力層；24 層 2B 模型預設接在 **L3／L11／L19** 後（零起算）。Loop 的第 3 組會在兩輪合併後只加一次。兩張 65,536 × 64 的表加上三組獨立閘門和寫回，共新增 **9,961,472** 個參數；權重 BF16 19 MiB／FP32 38 MiB，不含索引、優化器及梯度。

```bash
./lai plan cpt --architecture loop --ple --data data/cpt
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture loop \
  --ple --output runs/cpt-ple
```

checkpoint 內含查表索引。續跑保持組別不變；下一個 SFT 階段可繼承。評估會復原 PLE 並停用生成快取。CUDA 分層使用序列 MP。各階段與硬體限制見[訓練階段](training-stages.zh-TW.md)與 [MTP](mtp.zh-TW.md)。
