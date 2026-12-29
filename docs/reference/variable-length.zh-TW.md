# 變長序列打包

[首頁](../../README.zh-TW.md) · [English](variable-length.md) · **繁體中文**

直接執行 `kai train` 時，未指定 token 預算會使用固定樣本數。指定 `--token-budget` 後，訓練器依完整 CPT 視窗或 SFT 對話的長度決定微批大小，各筆樣本彼此隔離。

| 設定 | 分組方式 |
| --- | --- |
| `--packing bucket` 或新訓練只給預算 | 將相近長度排在一起。每批的列數乘以最大長度須在預算內，短於最長列一半的樣本另開一批。 |
| `--packing bfd` | 用 Best-Fit Decreasing 填入完整序列，移除 padding。 |
| `--packing off` 並給預算 | 實體預算 padded BFD：列數乘以最長 decoder 長度須在預算內。 |

舊 checkpoint 續跑時可省略分組參數，KAI 會恢復原順序。分桶記錄 `grouping=length-v1`，新版 padded BFD 記錄 `grouping=physical-bfd-v1`；舊版 padded checkpoint 保留原本以有效 token 加總的分組，即使補齊後超過預算。

## 以實際長度選擇配置

```bash
./kai plan cpt --goal throughput --data data/cpt
./kai plan sft --goal throughput --data data/sft --token-budget 4096
./kai verify --focus batching --examples 16 --max-length 128 --token-budget 640
```

Plan 先篩選顯存、計算量和 padding。在準備好的資料上依長度分位抽樣，保留每筆的監督長度，測速用隨機權重和 token ID。自動微批從全域筆數的合法因數挑選邊界和代表性中間值。有變長資料時也考慮分桶和 BFD，預算預設為 `max_length - 1`。指定 `--token-budget` 只比較 token 分組，`--packing` 可固定分組。指定 `--global-batch-size` 就只考慮固定筆數。

每組測速都用相同的樣本和監督量。終端列出微批平均序列數、padding 比例與實際後端。同一配置的分段核心若達到全場最快吞吐量的 95%，Plan 會優先選擇依賴較少的實測路徑。短測結果只適用於當次資料分布、硬體和精度。自動採用 token 分組時，Plan 會依樣本估算梯度累積次數，每次更新的實際樣本數會變動。需要固定每步樣本數時，請用 `--global-batch-size`。

## 使用方式

```bash
# 規劃打包訓練。JSON 包含解析後的政策與第 0 輪 token 指標。
./kai plan cpt --data data/cpt --packing bfd --token-budget 4096 --json plan.json

# 每張卡、每個微批使用 4096 個 decoder token 預算。
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-packed \
  --packing bfd --token-budget 4096

# 把 8192 視為一次完整 optimizer 更新的預算。
./kai train sft --model Qwen/Qwen3.5-2B --data data/sft --output runs/sft-packed \
  --packing bfd --token-budget 8192 --token-budget-scope global \
  --gradient-accumulation 8 --no-packing-shuffle
```

`bucket` 與 `bfd` 必須搭配 `--token-budget`。預算計算的是 **decoder 輸入 token**（`prompt + target - 1`），不是詞表投影次數或監督 token 數。全域預算會除以資料平行程序數與梯度累積數，有效預算最低為 1。訓練器自動決定每個微批的樣本數；token 規劃的微批不再由 `--batch-size` 切片。

打包支援單卡、DDP、FSDP2 與串行模型平行；不支援 `--mp-pipeline`，規劃器也不會自動選出該配置。

## 共用樣本格式

`training.variable.VariableLengthExample` 是 CPT／SFT 共用的表示：

| 欄位 | 意義 |
| --- | --- |
| `input_ids` | 完整且不截斷的 `prompt + target`。 |
| `labels` | 每個 decoder 輸入一個標籤；位置 `i` 預測 `input_ids[i + 1]`。SFT prompt 位置為 `-100`。 |
| `position_ids` | 從零開始、連續，並在每個樣本重新起算。 |
| `loss_mask` | 與 `labels` 對齊的布林監督遮罩。 |
| `sample_id`、`document_id` | 穩定的樣本與來源文件識別碼。 |
| `sample_index`、`document_index`、`source_length` | 排序與來源資訊。 |

`VariableLengthBatch` 把完整樣本扁平化成一個實體列，並記錄 `cu_seqlens`、`max_seqlen`、每個樣本的切片，以及連續同文件區段。packed collator 輸出扁平 `input_ids`／`labels`、逐樣本重設的 `position_ids` 與邊界；padded collation 不會產生 packed boundary 鍵。

## 確定性規劃

1. 只讀取樣本長度與監督長度中繼資料。
2. 依所選政策分桶或打包。超預算樣本單獨成完整 bin，不截斷。
3. 可依執行 seed 打亂樣本與完成的 bin；每輪使用新的確定性 seed 並重新打包。
4. 把完整微批組成 optimizer 更新。DDP／FSDP2 先讓各 rank 的微批數相同，再最小化 `physical_tokens + supervised_tokens` (bucket) / `valid_tokens + supervised_tokens` (BFD)，最後以兩類 token 數打破平手。
5. 只讀取目前 rank 所需 bin 的資料列。

政策、seed、有效／原始預算、來源雜湊與 packed 能力記錄都會存入 run 簽章。續訓省略 batching 旗標時會繼承原政策；政策改變則拒絕續跑。跳過異常批次時仍沿用同一確定性資料游標，不套用 optimizer 更新。

## 樣本隔離

不會建立稠密的 block-diagonal attention mask。

- **Full attention：** CUDA 使用目前 Transformers FlashAttention 的 varlen 介面；其他後端對每個樣本各做一次 causal SDPA，工作量為各樣本長度平方的總和。
- **Gated DeltaNet** 使用 `--varlen-gdn auto` 探測[原生 packed GDN](varlen-gdn.zh-TW.md)。通過前向與反向驗證時，每層各執行一次帶 `seq_idx` 的 convolution 和帶 `cu_seqlens` 的 FLA 呼叫。無法使用時會逐樣本執行，分別重設 recurrent state 和 convolution 歷史。指定 `native` 會在探測失敗時停止。
- **RoPE／PLE：** 逐樣本重設位置，避免跨樣本 rotary 與 N-gram 歷史。
- **MTP：** 目標使用 packed 實體偏移，但在樣本邊界遮罩；即使所有樣本都短於 hop，仍會執行一次零權重的隔離預測，讓 MTP 參數留在分散式計算圖中。
- **Projection：** 主 NTP 與 MTP head 會先壓縮忽略位置再做詞表投影，answer-only SFT 不必投影 prompt logits。

支援並驗證 Hugging Face flattening 別名（`cu_seq_lens_q/k`、`max_length_q/k`、`seq_idx`）是否與標準邊界一致。逐樣本 stock forward 前會移除所有 packed metadata。

## 指標與驗收

Token 規劃的更新會在 `metrics.jsonl` 增加：

- `valid_tokens`、`supervised_tokens`、`valid_tokens_per_second`、`supervised_tokens_per_second`；
- `padding_ratio` 與 `packing_utilization`；
- `rank_valid_tokens`、`rank_supervised_tokens`、`rank_workload` 及其差值／比例；
- 既有 `peak_allocated_bytes`／`peak_allocated_per_gpu` 顯存峰值。

梯度正規化一律使用**全域監督 token 數**。空尾 rank 會執行確定性的真實 fallback 微批，但權重為零，以保留 collective 且不把重複資料計入分母。`rank_tokens` 保留為 `rank_valid_tokens` 的舊別名。

`kai plan` 在有備好長度資料時輸出第 0 輪 token 指標。Token batching 的 VRAM 估計會優先使用實際備好資料的 BFD bin 矩形，否則使用最壞情況的實體 token 上界。`kai bench-train` 輸出 candidate／baseline 的純 token 輪次規劃；計時更新仍使用相同的舊版固定批次，不能解讀為 packed kernel 實測。

CPU 回歸測試涵蓋格式驗證、BFD 完整性、確定性 resume、rank 平衡、padded／packed 數值與梯度等價、segmented attention、S0、MTP 邊界，以及 CLI／plan 整合。原生 packed GDN 的 CPU reference 測試與可選 CUDA 驗收見[原生變長 GDN](varlen-gdn.zh-TW.md)。在目標 GPU 上，也應以相同資料與 seed 比較 packed 與隔離執行：

```bash
python -m unittest -v tests.test_variable tests.test_token_batching tests.test_varlen tests.test_varlen_gdn
./kai doctor --packing bfd --token-budget 4096
./kai train cpt --data data/cpt --output runs/cpt-packed \
  --packing bfd --token-budget 4096 --eval-every 0
```

請一起檢視 loss 曲線、`valid_tokens_per_second`、`supervised_tokens_per_second`、每張卡的顯存峰值與 rank 工作量差異。打包雖移除 padding，但會改變 attention 形狀並增加逐樣本 kernel 呼叫，對短 SFT 對話尤其明顯；不保證一定加速。
