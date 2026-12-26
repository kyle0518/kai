# 訓練步驟效能分析器（Step Profiler）

分支：`feat/training-profiler`

基線：`82cd35b19176cd1f757389f1a16916199d057ec1`（本地已提交的 `main`）

`training/step_profiler.py` 提供低負擔、可關閉、有界的訓練步驟計時。日常模式只保留數值摘要；`trace` 必須明確啟用，且只在選定的少量步驟執行。預設為 `off`，不會建立 CUDA event、收集 tensor、註冊 hook、同步裝置或發起 collective。

本分支**沒有修改共用訓練迴圈、CLI、Plan 或相容性檢查**。`evaluation/bench_step_profiler.py` 是可直接執行的真實更新整合示範；下方列出整合者應接入的呼叫位置與來源雜湊影響。

## 快速重現

所有命令都限制為單執行緒。CPU 回歸：

```bash
cd /tmp/kilo2/feat-training-profiler
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 -m unittest -v tests.test_step_profiler tests.test_bench_step_profiler

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 evaluation/bench_step_profiler.py demo \
  --device cpu --steps 12 --warmup 2 --sample-interval 3 \
  --data-wait-ms 1 --report-interval 3 --include-tail \
  --json /tmp/kilo2/step-profiler-demo.json

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 evaluation/bench_step_profiler.py bench \
  --device cpu --steps 40 --repeats 3 --report-interval 10 \
  --json /tmp/kilo2/step-profiler-bench.json
```

獨立 GPU 環境（未在此開發機執行）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 evaluation/bench_step_profiler.py demo \
  --device cuda --steps 20 --hidden 256 --sample-interval 2 \
  --trace-steps 1 --report-interval 5 --include-tail --verify-gpu-trace

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 evaluation/bench_step_profiler.py bench \
  --device cuda --steps 80 --hidden 256 --repeats 5 \
  --sample-interval 5 --trace-steps 1 --report-interval 20 --verify-gpu-trace \
  --json /tmp/kilo2/step-profiler-gpu-bench.json
```

`demo` 會以固定 seed 分別執行 `off` 與所選模式，並比較樣本、每步 loss、最後一步梯度、更新後權重，以及 `--include-tail` 時的驗證 loss／model+optimizer checkpoint 指紋。`--include-tail` 會把最後一次更新換成較小的 batch（`batch_size=1` 時改短序列），真正覆蓋不足一批的 loss 正規化與 token 計數。`bench` 讓每個模式在獨立單執行緒程序中執行，以中位數回報牆鐘、程序峰值 RSS 與相對 `off` 的開銷；牆鐘包含週期性 `summary()` 與最終 `close()`／`summary()`，不包含測速後才進行的 parity hash。不會把資料集、權重或 raw trace 寫進 Git。

## API

```python
from training.step_profiler import StepProfiler, StepProfilerConfig, TokenCounts

profiler = StepProfiler(
    StepProfilerConfig(
        mode="summary",       # off | summary | trace
        warmup_steps=5,
        sample_interval=10,
        max_steps=100,
        max_events=4096,
        max_spans=65536,     # 上限包含尚未關閉的 span
        trace_steps=3,        # 只有 trace 模式使用
        trace_topk=20,
    ),
    rank=rank,
    world_size=world_size,
)

profiler.begin_step(step=attempt)
with profiler.span("data_wait"):
    ...
with profiler.span("model_forward", device=device):
    with profiler.span("projection_ce", device=device):
        ...
profiler.end_step(
    tokens=TokenCounts(padded=1024, effective=900, supervised=700),
    global_tokens=TokenCounts(padded=4096, effective=3600, supervised=2800),
)
report = profiler.summary()
print(profiler.format_terminal(report))
profiler.close()
```

- `begin_step(step=...)` 使用零基、嚴格遞增的步驟編號；分散式應使用所有 rank 一致的 `attempt`，而非可能因 skip 而重複的 optimizer step。
- 暖機為 `step < warmup_steps`；取樣為 `(step - warmup_steps) % sample_interval == 0`。`max_steps` 限制被選中的記錄數，包含 skip／fail。`max_spans` 限制所有保留的 span record（含 active span）；達到上限後的 span 仍會執行與傳遞例外，但不記錄，並在摘要計數。
- `span(name, device=None)` 預設是 CPU monotonic wall time。傳入 CUDA device 才會建立 event；event 在進入與離開時記錄於同一個指定 stream（未指定時為當時的 current stream）。
- `nested=False` 可 suppress 自動 parent 關係，用來表達通訊與反向這類語意上重疊的頂層工作。重疊只依 CPU wall 區間標記，不用它推導 GPU 通訊時間。
- `end_step(status=...)` 支援 `ok`、`skipped`、`failed`。span 拋例外且未明確指定狀態時，預設記為 `failed`。未關閉的 span 會在同一時間點收斂，避免負時間與跨步殘留。
- `TokenCounts` 只接受 Python 整數，不接受 tensor。`padded`、`effective` 若無法可靠觀察就傳 `None`；摘要會顯示 `n/a`，不會從 padding ratio 或剩餘時間反推。
- `global_tokens` 是整個 rank group 已去重的該步工作量。未提供時，分散式摘要將各 rank 的 local token 各加一次；呼叫者必須確保 local token 互不重疊。同一次摘要視窗內不可混合 `reported_global` 與 `sum_local`；混合時 token 總數與速率會是 `n/a`。
- `summary()` 回傳 JSON serializable 結構，包含樣本數、p50/p95、有效／監督 token 吞吐、peak memory、data wait、skip／fail、巢狀與重疊標記。
- `close()` 冪等；若有 active step，會以 failed 收斂。close 後仍可讀取數值摘要，但不能開始新步驟。

## 計時與可信度

| 欄位 | 觀測方式 | 限制 |
|---|---|---|
| step wall | monotonic clock，從 `begin_step` 到 `end_step` | 包含驗證、checkpoint 與 trace 啟動／停止；不含 step 外的日誌通訊 |
| data wait / CPU collate | monotonic clock | CPU wall，不代表 GPU 時間 |
| H2D / forward / projection+CE / backward / gradient / optimizer | 同裝置、同 stream 的 CUDA event | event 未 ready 時標記 pending，不 synchronize |
| communication | 明確包住 communication 呼叫的 span | DDP bucket hook 若未插樁即為未量測；絕不由 step 減其他段推測 |
| explicit wait | 在目的 stream 上包住 `wait_stream` 與後續 event | MP 跨卡不直接相減異裝置 event |
| validation / checkpoint | monotonic clock 或該步驟實際使用的 device event | 只在被插樁且發生的步驟計入 |
| peak memory | 讀取既有 `max_memory_allocated` / `max_memory_reserved` | 永不呼叫 reset；代表現有訓練計數器的峰值 |

CUDA event 使用非阻塞 `query()`，只有兩個 event 都 ready 才讀 `elapsed_time()`。因此摘要可能在 GPU 工作結束前顯示 `pending/unmeasured`；稍後再呼叫 `summary()` 即可。CPU 或無 CUDA 時，GPU span 明確標為不可用，CPU wall 仍可讀；CUDA device probe 失敗也會保留可執行的 span，並標記 `device_error` 而不是中斷訓練。

`trace` 使用有步數上限的 `torch.profiler`，只保留 top operators 的聚合計數與 CPU／device 時間；內部保留完整 operator 聚合，輸出的 top-k 可提前更新而不會遺失後續貢獻。`record_function` 的建立、進入或離開失敗只會記錄警告，不阻止 span body 執行，也不會吞掉訓練 exception。不匯出 Chrome trace、不保存 raw event、shape、stack 或 tensor。Trace 的啟動／停止可能 synchronize，且開銷通常明顯高於摘要，因此不應作為日常模式。

## 訓練迴圈整合呼叫位置

以下行號對基線 `82cd35b`；整合後請以函式與註記定位。

| 位置 | 建議插樁 |
|---|---|
| `training/train.py:1557` | 在 `t0 = perf_counter()` 前 `begin_step(step=attempt)`，讓 data wait 納入 step wall |
| `training/train.py:1563-1590` | `data_wait` 包住 rows/materialize；`group.numbers` 另行用 `communication`，不要推測 |
| `training/train.py:76-104` `collate` | Python list 建立用 `cpu_collate`；`torch.tensor(..., device=device)` 用 `h2d`。現況兩者相連，若不改 collate 就只保留可觀察的合併欄位 |
| `training/variable.py` `packed_collate` | 同樣區分 CPU packed 準備與 device transfer；無法拆分時標註合併 |
| `training/train.py:141-149` `loss_sum` | `model_forward` 包住 model call；standard full-logit CE 用 `projection_ce`。Linear CE 已包含在 forward 內時，CE span 會自動成為巢狀 |
| `kai_model/projection.py:49-75` | 在 `project()` 與 `_fused()` 內層包 `projection_ce`，不要在 `linear_ce()` 外層再包一次。Chunked checkpoint 的反向重算會發生在 `backward` span 內，同名 span 因而正確標記巢狀／重算 |
| `training/train.py:353-374` | `backward` 包住非分散式 microbatch backward |
| `training/distributed.py:127-155` | `backward` 包住 DDP/FSDP2 backward；`dist.all_reduce`（158-162）另包 `communication`。DDP bucket hook 沒有 trace 時標未量測 |
| `training/mp_pipeline.py:137-179` | 各 device stream 上的 decoder/head/backward 分別計時；`wait_stream` 另包 `explicit_wait`，使用目的 stream 的 device。不得跨 `cuda:0`／`cuda:1` event 相減 |
| `training/train.py:379-407` | `gradient_processing` 包 unscale、norm/finite check 與 clipping |
| `training/train.py:408-409` | `optimizer` 只包 `scaler.step` / `scaler.update` |
| `training/train.py:1686`、`1759` | `checkpoint` 包一般儲存與 best checkpoint |
| `training/train.py:1722-1730` | `validation` 包驗證；非 lead rank 仍須進入相同的 finally／end-step 路徑 |
| `training/train.py:1761` 前 | `end_step(...)`，此時 wall 已包含驗證與 checkpoint |
| skip 路徑 `training/train.py:1633-1644` | 在 `continue` 前 `end_step(status="skipped", ...)`；hard failure 用 `finally`／`abort_step` 記 failed |
| `training/wandb_monitor.py:56-78` | lead rank 可從 summary 抽取 numeric scalar；不要傳 raw steps、trace 或 tensor |

### 安全分布式摘要

`summary(distributed=True)` 是唯一會發起 `all_gather_object` 的路徑，而且必須由呼叫者明確指定。所有 rank 必須在相同 completed-step barrier、相同取樣視窗一起呼叫；不可只在 lead rank 或某個 rank-local branch 呼叫。使用內建 `torch.distributed` gather 與非預設 `process_group` 時，gather payload 與回報會改用 group-local rank／world size，並保留 `global_rank`；建構子參數仍可描述全域 rank。自訂 `gather` callback 必須自行負責 rank mapping。

建議：

1. 每個 attempt 在所有 rank 都完成 `end_step`。
2. 在既有的 rank-consistent collective 之後，或訓練結束的共同 barrier，每隔固定間隔呼叫 `summary(distributed=True)`。Per-step 可放在 `training/train.py:1765` 構造 row 與 checkpoint／validation 之後、lead-only `monitor.log` 之前；最終彙總必須在所有 rank 都還活著時完成，特別是不得只放在 lead 的最終化區塊（非 lead 約在 `train.py:1807` 提前返回）。
3. 彙總以每個 step 的**各 rank 最大 wall time**為分母，token 使用一次全域去重計數；slow rank 依最大步長出現次數列出。
4. rank 0 負責終端列印與 W&B；其他 rank 仍參與 gather，但不列印。
5. 若 rank 間 step 視窗不一致、`global_tokens` 報告互相矛盾，或視窗內混合 local/global token 計數方法，summary 會標記不一致並拒絕給出全域 token 總數與吞吐，而不是猜測。終端也會印出原因。
6. 不要在未保證所有 rank 一起失敗的 local exception path 發起 profiler collective；同步過的 `NonFiniteLoss` 路徑才具備相同條件。

## 來源雜湊與相容性

本分支只新增獨立模組、測試、示範／benchmark 與文件，因此沒有改動既有 resume signature。整合者接入共用訓練迴圈時：

- 必須將 `training/step_profiler.py` 加入 `signature['source_sha256']`，否則 resume 不會綁定 profiler 實作。
- `training/train.py` 本來就會被簽章；任何插樁編輯都會改變其 hash。
- 若也修改 `training/distributed.py`、`training/mp_pipeline.py`、`kai_model/projection.py` 或 `training/variable.py`，需將實際被執行且影響行為的路徑納入簽章；`mp_pipeline.py` 目前僅在 MP 路徑加入。
- 既有 hash 可能同時影響 `training/data_cache.py` 的 cache identity。舊 resume／artifact 必須在 `training/data_cache_compat.py` 使用精確、可審核的 old/new hash bridge；不得放寬成通用 tolerance，也不得跳過相容性檢查。
- CLI 開關、Plan 決策與預設訓練行為由整合者統一接入；本分支不新增訓練 CLI 參數。

## 效能目標與判讀

- 摘要模式目標：相對 `off` 的牆鐘開銷 **< 2%**。
- `bench` 會印出每個模式自身的 `overhead_ms`、`overhead_percent`、峰值 RSS 與 delta；overhead 使用**同一 repeat 的 off 配對差值中位數**，降低共享宿主時鐘漂移的誤導。摘要超標時會建議提高 `--sample-interval`。量測包含 `--report-interval` 指定的週期性摘要與最終 `close()`／`summary()`；JSON 另含 finalization 時間、配對樣本與 fingerprint coverage。
- RSS 包含 Python／PyTorch baseline，在測速與 parity hash 之前取樣，適合比較同環境的絕對值與差值；不代表 CUDA allocator 的額外配置。
- GPU trace 另以 independent CUDA events 包住同一個 `aten::mm`，在 benchmark 明確 synchronize 後比對 event 時間與 trace operator device time。驗證失敗會讓 `demo`／`bench` 以非零狀態結束；沒有 CUDA 時必須回報 skip，不能宣稱 GPU 達標。

## 本機實測（CPU）

環境：Python 3.12.16、PyTorch 2.12.0+cpu、NumPy 2.5.5、Linux aarch64、所有執行緒設為 1。

- `tests.test_step_profiler` + `tests.test_bench_step_profiler`：48 tests，全數通過。
- 真實更新 demo（12 steps、`--include-tail`、`--report-interval 3`）：`off` 與 summary 的 samples、losses、最後一步 gradients、weights、validation、checkpoint 指紋全數一致；另以 4 steps 的 trace demo 驗證同一組 parity。
- 最終三模式 benchmark：1000 steps、`hidden=256`、3 repeats、`sample_interval=50`、`trace_steps=1`、`report_interval=100`、`--include-tail`。

| 模式 | wall 中位數 | 配對 overhead | peak RSS | RSS delta |
|---|---:|---:|---:|---:|
| off | 1.831924 s | 0 | 315.95 MiB | 0 |
| summary | 1.940550 s | +3.88% | 315.78 MiB | -0.17 MiB |
| trace | 1.884122 s | +7.90% | 321.08 MiB | +5.13 MiB |

三模式跑法中 summary 為 +3.88%，因此該次未達 <2% 目標，benchmark 建議把 `sample_interval` 從 50 提高到 130。追加 7 repeats 的 off/summary 配對量測得到 +1.80%（off 1.766320 s、summary 1.795244 s），但前後共用 host 的結果曾出現負值與更高正值，顯示時鐘漂移仍足以影響小開銷量測；因此只把 +1.80% 視為 smoke 通過，**不宣稱已在獨立環境穩定達到 <2% 目標**。RSS delta 接近零可視為 summary 沒有明顯程序記憶體成長，但不是 GPU allocator 量測。GPU 未實測；`--verify-gpu-trace` 在 CPU 環境明確回報 `skipped: CUDA unavailable`，且驗證失敗會以非零狀態結束。

本次 benchmark 使用輪換順序的新程序以隔離 RSS，並以同 repeat 的 off 配對差值中位數計算 overhead；仍在共用 CPU host 上，屬於 smoke 量測而非獨立環境正式結果。多 rank／GPU 需在獨立環境重跑。

## 限制

- 不支援 TPU event；TPU 只保留 CPU wall，並不推測 accelerator 時間。
- 不以 CPU kernel launch 時間代替 GPU execution time。
- 沒有 communication span／trace 時，comm 時間就是未量測。
- Torch profiler trace 可能隨版本不同而改變 overhead；短窗口與 top-k 限制不能消除所有 profiler 成本。
- Peak memory 是訓練程序既有計數器，不是 profiler 單獨配置量。
- 本分支未在 GPU、多程序或大型模型上實測；這些項目需在獨立環境使用上方命令驗證。
