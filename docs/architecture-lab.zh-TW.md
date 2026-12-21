# Qwen3.5-2B 架構對照

[首頁](../README.zh-TW.md) · [English](architecture-lab.md) · **繁體中文** · [Loop](dual-loop.zh-TW.md)

## 先選一個要驗證的改動

| 選項 | 改了什麼 | 旗標 |
| --- | --- | --- |
| Dense | 原版 24 層 Qwen3.5 文字解碼器，更新所有參數。 | 不加 `--loop` |
| Loop | L8–L11、L12–L15 各跑兩輪，兩個寫回閘門以零起步。 | `--loop` |
| Gated Residual | Attention／DeltaNet 與 MLP 的殘差增加閘門，初始化不改變原輸出。 | `--gated-residual` |
| N-gram PLE | 共享一組精確 bigram/trigram 表。各位置有自己的寫回，預設接第 1、3、5 組。 | `--ple`；可加 `--ple-groups 1,3,5` |
| 遞迴 MTP | 用原本的共享模組預測後面的 token；預設每次 optimizer 更新從 1–2 步抽一次。 | `--mtp`；可加 `--mtp-min-depth 2 --mtp-max-depth 3` |

基礎架構只有 Dense 和 Loop。其餘是獨立開關，先比較單項，再根據結果測組合。如果補上正確前文就能解題，先修資料或檢索，不必先加模型深度。

## 做可比較的對照

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-dense
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --output runs/cpt-dualloop
./lai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

固定 tokenizer、底模版本、資料切分、長度、優化器與 GPU 時間。記錄有效監督 tokens、峰值顯存、生成延遲及未見繁中題的品質。單步冒煙測試只能確認能存檔和重載，不代表提升品質。

## N-gram PLE 接線

沿用 Qwen tokenizer，只從訓練集統計相鄰 token。每組是三個 DeltaNet 加一個全注意力層；新模型預設接在 **L0／L8／L16** 後（零起算），即第 1、3、5 組的第一個 DeltaNet。Loop 第 3 組在第一次跑完 L8 後注入，重訪不再注入。兩張 262,144 × 64 的表加上三組獨立閘門和寫回，共新增 **35,127,296** 個參數；權重 BF16 67 MiB／FP32 134 MiB，不含索引、優化器及梯度。

```bash
./lai plan cpt --loop --ple --data data/cpt
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --ple --output runs/cpt-ple
```

checkpoint 內含查表索引與表的尺寸。已訓練的 65,536 列舊表在續跑或跨階段繼承時，仍保留原尺寸和 L3／L11／L19 接點。續跑保持組別不變；下一個 SFT 階段可繼承。評估會復原 PLE，預設保留生成快取。CUDA 分層使用序列 MP。各階段與硬體限制見[訓練階段](training-stages.zh-TW.md)與 [MTP](mtp.zh-TW.md)。
