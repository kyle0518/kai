# Qwen3.5 架構對照

[首頁](../README.zh-TW.md) · [English](architecture-lab.md) · **繁體中文** · [Loop](dual-loop.zh-TW.md)

## 依 Qwen3.5 深度選層

KAI 以[官方 Qwen3.5](https://huggingface.co/collections/Qwen/qwen35) 的文字主幹做全參數訓練。表中 8 種尺寸的原始指令權重都已鎖定版本。0.8B、2B、4B、9B 和 35B-A3B 也可加上 `-Base`。規劃時可以離線建立這些模型的形狀。請使用原始權重，預量化 FP8、GPTQ、GGUF 和視覺訓練不在此支援範圍。MoE 會保留路由器與所有專家，規劃顯存時須計入全部參數。內部的 `dense` 設定表示單次通過原始主幹，MoE 仍為 MoE。

```bash
./kai plan cpt --model Qwen/Qwen3.5-4B --loop --ple --gated-residual --mtp
```

下表的層號從 0 開始。每四層為一組。預設 Loop 取中間兩個**四層核心**（共 8 層），剩餘組數無法均分時選較前面的區間。`--loop-layers N` 可調整新模型的中央寬度：N 必須是 4 的倍數且至少 8，並在核心前後各保留至少一個完整四層組。執行順序仍為 A→A→B→B，維持兩個獨立閘門；N 含奇數個組時，B 多分一組。第二次快取接在全部實體層之後，因此深度 D、寬度 N 的模型有 D+N 次邏輯層執行與快取槽。

全新 Dense 配置的 PLE 改在三個段落邊界寫回：L0、核心起點 S、核心結束 S+N，且每個位置只在首次執行後注入。預設 Dense 位置因此為 24 層的 0／8／16、32 層的 0／12／20、64 層的 0／28／36。可用從 1 起算的 `--ple-groups` 覆寫，例如 4B 預設等同 `--ple-groups 1,4,6`。續訓沿用已保存的架構區間與 PLE 索引，不會把舊索引移到新預設；舊有家族配置保持不變。

| Qwen3.5 | 層數 | Loop A | Loop B | PLE | Loop 執行層次數 |
| --- | ---: | --- | --- | --- | ---: |
| 0.8B / 2B | 24 | 8–11 | 12–15 | 0, 8, 16 | 32 |
| 4B / 9B | 32 | 12–15 | 16–19 | 0, 12, 20 | 40 |
| 35B-A3B | 40 | 16–19 | 20–23 | 0, 12, 28 | 48 |
| 122B-A10B | 48 | 20–23 | 24–27 | 0, 16, 32 | 56 |
| 397B-A17B | 60 | 24–27 | 28–31 | 0, 20, 40 | 68 |
| 27B | 64 | 28–31 | 32–35 | 0, 28, 36 | 72 |

例如 `--model Qwen/Qwen3.5-4B --loop --loop-layers 16 --ple` 會選 A=L8–L15、B=L16–L23，全新 PLE 位置為 L0／L8／L24，共 48 次邏輯層執行。表格展示的是預設 N=8，使用者不需要依尺寸手工維護選層表。

## 先選一個要驗證的改動

| 選項 | 改了什麼 | 旗標 |
| --- | --- | --- |
| Dense | 原版 Qwen3.5 文字解碼器，更新所有參數。 | 不加 `--loop` |
| Loop | 中間兩個可變長度核心各跑兩輪（預設共 8 層），兩個寫回閘門以零起步。 | `--loop`；可加 `--loop-layers N` |
| Gated Residual | Attention／DeltaNet 與 MLP 的殘差增加閘門，初始化不改變原輸出。 | `--gated-residual` |
| N-gram PLE | 共享一組精確 bigram/trigram 表。各位置有自己的寫回，預設按深度分布。 | `--ple`；可加 `--ple-groups 1,3,5` |
| 遞迴 MTP | 用原本的共享模組預測後面的 token；預設每次 optimizer 更新從 1–2 步抽一次。 | `--mtp`；可加 `--mtp-min-depth 2 --mtp-max-depth 3` |

基礎架構只有 Dense 和 Loop。其餘是獨立開關，先比較單項，再根據結果測組合。如果補上正確前文就能解題，先修資料或檢索，不必先加模型深度。

## 做可比較的對照

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-dense
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --output runs/cpt-dualloop
./kai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

固定 tokenizer、底模版本、資料切分、長度、優化器與 GPU 時間。記錄有效監督 tokens、峰值顯存、生成延遲及未見繁中題的品質。單步冒煙測試只能確認能存檔和重載，不代表提升品質。

## N-gram PLE 接線

沿用 Qwen tokenizer，只從訓練集統計相鄰 token。每組是三個 DeltaNet 加一個全注意力層。以 2B 的預設寬度為例，接在 **L0／L8／L16** 後（零起算），即第 1、3、5 組的第一個 DeltaNet。Loop 第 3 組在第一次跑完 L8 後注入，重訪不再注入。自訂寬度時，中間位置跟著實際序列化核心邊界移動；加寬核心內部的讀取器也只在首次訪問注入。兩張 262,144 × 64 的表加上三組獨立閘門和寫回，共新增 **35,127,296** 個參數；權重 BF16 67 MiB／FP32 134 MiB，不含索引、優化器及梯度。

```bash
./kai plan cpt --loop --ple --data data/cpt
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --ple --output runs/cpt-ple
```

checkpoint 內含查表索引與表的尺寸。已訓練的 65,536 列舊表在續跑或跨階段繼承時，仍保留原尺寸和 L3／L11／L19 接點。續跑保持組別不變；下一個 SFT 階段可繼承。`--resume` 與同類型階段轉移省略 `--loop-layers` 時會沿用確切的舊核心區間；明確要求不同寬度會被拒絕，不會靜默把舊閘門套到新邊界。評估會復原保存的 PLE 與 Loop 配置，預設保留生成快取。CUDA 分層使用序列 MP。各階段與硬體限制見[訓練階段](training-stages.zh-TW.md)與 [MTP](mtp.zh-TW.md)。
