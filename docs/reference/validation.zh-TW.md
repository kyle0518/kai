# 多資料集驗證

[首頁](../../README.zh-TW.md) · **繁體中文** · [English](validation.md) · [指令參考](cli-reference.zh-TW.md)

`--validation-config` 可讓 CPT 或 SFT 訓練選用多層級、多資料集驗證。未提供時，`--validation-windows`、`--eval-every`、舊版驗證與舊版最佳 checkpoint 挑選方式維持原行為。

驗證不會建立梯度、改變學習率或停止訓練。驗證一旦中斷，也不會發佈結果。

## 設定資料集與層級

```yaml
default_kind: cpt

datasets:
  - name: traditional-chinese
    path: ../data/validation/target.jsonl
    role: target
  - name: english
    path: ../data/validation/english.jsonl
    role: retention
  - name: code
    path: ../data/validation/code
    file: heldout.jsonl
    role: retention

quick:
  max_rows: 128
  max_tokens: 20000
  method: stratified
  seed: 42

batch_size: auto
token_budget: 8192
baseline_full: true
final_full: true

scheduler:
  mode: auto
  basis: tokens
  quick_budget: 0.03
  full_budget: 0.02
  min_quick_tokens: 1
  min_full_tokens: 1
  checkpoint_aware: true

selection:
  objective: traditional-chinese
  metric: loss
  mode: min
  constraints:
    english:
      max_relative_increase: 0.02
      max_absolute_increase: 0.05

monitoring:
  degradation_warn: 0.05
  degradation_info: 0.01
  overfit_gap: 0.10
  stagnation_window: 5
  stagnation_relative: 0.005
```

資料集與 benchmark 路徑都以 YAML 檔案所在目錄為基準。資料集 `path` 可指向 JSONL 檔或目錄。目錄模式優先使用 `file`，否則使用 `validation.jsonl`；若只有一個 JSONL 檔的純評估目錄，也可直接使用該檔。`default_kind` 可設 `cpt` 或 `sft`，個別資料集可用 `kind` 覆蓋。

- CPT 每列需有非空 `text`。文件會依訓練方式切成有長度上限的視窗。
- SFT 支援 `messages`、`conversations` 與 `instruction`／`input`／`output` 等對話格式，只監督最後一則助理回答。
- 至少一個資料集需設 `role: target`。可有多個 target 或 retention；名稱不綁定語言或領域。
- 資料集指紋包含來源內容、tokenizer、種類、最大長度與實際觀察到的長度。資料或協定變更時，不會默默更新可比較基準。

## Quick、Full 與 Final Full

| 層級 | 資料 | 用途 |
| --- | --- | --- |
| Quick | 依監督目標長度分四位群，並套用列數或監督 token 上限 | 頻繁、低成本訊號 |
| Full | 每個設定資料集的全部列 | 可比較基準與最佳 checkpoint 挑選 |
| Final Full | 終點步數的 Full 驗證；若同一步數已有結果則沿用 | 最終報告與最終最佳 checkpoint 決策 |

Quick 使用四個監督長度分層。SHA-256 排序與最大餘數法讓選擇可重現。預算足以每層各選一列時，每層都會有代表列。超過剩餘監督 token 預算的整列會跳過，不會截斷。提示 token 不計入監督 token 預算。

預設週期性成本上限為 Quick 3%、Full 2%，兩者獨立於 capability benchmark 預算。`--eval-every N` 指定固定步數間隔；`--eval-every auto` 使用 YAML 的自適應預算；`--eval-every 0` 關閉兩個週期性層級，但保留基準與 Final Full 行為。續跑時省略 `--eval-every` 會沿用已存排程；明確指定 `N`、`auto` 或 `0` 則覆蓋它。

監控是唯讀的。它會回報目標變化、retention 退化、訓練／驗證落差與可比較協定下的停滯，但不會修改 LR 或中止訓練。

## 指標與執行

每個資料集保留自己的 loss。分散式全域 loss 為：

```text
sum(rank LossSum) / sum(rank ValidTokens)
```

不會取各 rank loss 的平均。指標記錄 `loss_sum`、`valid_tokens`、列數、經過時間、峰值記憶體與 tokens／秒。只有層級、資料集指紋、來源、選擇摘要與計分版本都相同時，Quick 與 Full 結果才可比較。

驗證使用獨立 batch size 與選用 token 預算。`batch_size: auto` 會探測實際轉換後的完整批次，遇到真正的 OOM 時退回 batch size 1。`--eval-batch-size N|auto` 可覆寫 YAML，並寫入 checkpoint 供續跑沿用。選用功能包含長度分桶、驗證專用的無 padding 打包批次、分塊交叉熵、選擇性 logits 與 gzip token cache。訓練 batch size 與梯度累積不控制驗證記憶體。

驗證中斷或不完整時，不會寫入歷史列、報告、排程觀察或最佳 checkpoint 更新。

## 最佳 checkpoint

在 YAML 加入 `selection` 並傳入 `--save-best`：

```sh
./kai train cpt --data work/data/cpt --output work/runs/cpt \
  --model Qwen/Qwen3.5-2B \
  --validation-config configs/validation.yaml \
  --eval-every auto --save-best --keep-best-previous
```

只有完整、有限且協定可比較的 Full 結果符合資格。目標可選任何已設定資料集，使用 `loss` 或 `perplexity`，模式可為 `min` 或 `max`。Retention 限制會對照 Full 基準檢查。只有 Quick 基準時，可挑第一個無限制的 Full 結果；有限制的挑選必須有 Full 基準。

Full 結果改善時會立即寫入 `checkpoint.best.pt`，並原子式發佈 `checkpoint.best.json` 校驗與分數旁檔。最佳結果提升時（含非例行儲存步數的 Full 結果），以及例行儲存步數完成驗證時，都會更新一般 checkpoint。驗證引擎即使不指定 `--keep-best-previous`，仍保留 `checkpoint.best.prev.pt` 及旁檔，供輪轉的一般 checkpoint 找回其記錄的最佳結果。輪轉中斷時可能留下暫時的 `checkpoint.best.recovery.pt` 及旁檔，請勿在恢復前刪除。續訓依實際記錄的最佳步數與分數匹配檔案，不會直接採用較新的最佳檔。最佳 checkpoint 包含有效驗證設定、資料集身分、排程、歷史、基準與已提升的最佳狀態，因此可直接 `--resume checkpoint.best.pt`。

`--best-loss-ema` 只適用舊版驗證。多資料集挑選一律使用 YAML 設定的原始目標分數。

## Capability benchmark

```yaml
benchmark:
  backend: command
  tasks:
    - ../benchmarks/capability.jsonl
  dataset_paths:
    - ../benchmarks/capability.jsonl
  training_paths:
    - ../data/cpt
  batch_size: 1
  run_at_end: true
  asynchronous: true
  output_name: benchmark
```

`backend: lm_eval` 會為指定任務執行已安裝的 `lm_eval` worker。`backend: command` 讀取 `KAI_BENCHMARK_COMMAND`，指令必須包含 `{checkpoint}` 與 `{output}`。佔位符會在 argv 項目內展開，包含 `--checkpoint={checkpoint}` 這種形式。

推論前會檢查本機 benchmark 檔與訓練路徑是否有完全相同檔案或正規化文字重疊。支援 instruction/output SFT 記錄與美化 JSON。缺少輸入或無法抽取文字時會回報 `unchecked`，不會誤報為通過污染檢查。Benchmark 狀態寫入 `benchmark/benchmark.json`；續跑時會重整中斷 worker 與過期或損壞的結果。

## 獨立評估

```sh
./kai evaluate --checkpoint work/runs/cpt/checkpoint.best.pt \
  --validation-config configs/validation.yaml --mode full \
  --output work/reports/cpt-full --device cuda
```

`--mode quick|full` 為必填。指令接受 checkpoint 檔或訓練目錄，只建立推論模型、不建立 optimizer，並寫入 `validation.json`、`validation.md`、`validation-history.json` 與 `evaluation.json`。只有資料集指紋、角色與選擇摘要都相符時，才會沿用 checkpoint 基準。`--batch-size auto` 沿用 YAML 設定；`--max-length` 可覆蓋 checkpoint 的 tokenize 長度。加上 `--benchmark` 會執行 YAML 設定的 capability benchmark。Token cache 沿用共用資料 cache 選項，未停用時使用 `<cache>/validation`。

## 輸出與續跑

- `metrics.jsonl`：週期性層級、各資料集 loss、驗證 token、時間、吞吐量與監控問題。
- `validation.json`／`validation.md`：最近一個完整結果與終端表格。
- `validation-history.json`：所有完整結果。
- `summary.json`：有效 eval 政策、驗證總計、排程狀態、最佳狀態與 capability benchmark。
- `training-report.md`：最終訓練與驗證報告。

續跑會沿用有效驗證 YAML、資料集指紋、評估 batch size、排程、基準、歷史與最佳狀態。設定或來源雜湊變更時會直接拒絕，不會比較不相容的分數。
