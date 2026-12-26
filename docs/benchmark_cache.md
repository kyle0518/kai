# Benchmark trial cache

`kai plan --benchmark-cache DIR` 會重用通過實機暖機、硬體與版本匹配、目前顯存檢查的計時。預設關閉。`kai verify` 一律重新測量。

## 使用

```python
from training.benchmark_cache import BenchmarkCache, make_key, check_eligibility

cache = BenchmarkCache('/tmp/kilo2/kai-benchmarks', ttl_seconds=7*86400,
                       max_entries=256, max_bytes=64*1024*1024)
key = make_key(context)  # context 必須完整；缺關鍵欄位直接 ValueError
result = cache.lookup(key)
if result.hit:
    # 不可直接採用 result.measurement；先重新檢查目前環境。
    gate = check_eligibility(result.record['context'],
        hardware_matches=current_hardware_matches,
        free_memory_bytes=current_free_per_card,
        safety_margin_bytes=current_margin,
        kernels_available=current_kernel_probe,
        compatibility_checks_passed=current_compat_checks,
        measurement=result.measurement)
    if not gate['eligible']:
        # 不可依快取推薦；呼叫者重新試驗或明確標記不可行。
        ...
store_result = cache.store(key, measurement)  # 僅 passed 且完整有限
# 或 cache.measure(context, worker, eligibility=..., force=False)
prune_result = cache.prune()
```

也可用 `cache.store_context(context, measurement)`，避免保存帶 context 的 `CacheKey`。純 SHA-256 字串可查詢既有檔案，但第一次寫入需要 context；不可回填猜測的 context。

### 狀態語意

- `lookup`：`hit`、`miss`、`expired`（邊界 `age >= ttl`）、`version_mismatch`、`corrupt`。命中附新鮮度、來源時間與原因。
- `store`：`stored`、`skipped`（OOM／timeout／nonfinite／unsupported／刻意略過／缺資料／非法值）、`io_error`、`invalid_context`。刻意略過由 worker/`measure` 回報，**不**持久化，之後仍可重測。
- `measure`：`hit`、`measured`、`remeasured`、`blocked`，或 worker 原本的失敗狀態。沒有目前資格檢查函式時，命中會 `blocked`，不會推薦。
- 寫入失敗不影響訓練；已有好紀錄不會被非法新紀錄覆蓋。唯讀、磁碟滿、毀損、讀寫競爭都是非致命結果。

## 鍵與隱私

`REQUIRED_FIELDS` 明列必須存在的 context 欄位：GPU 型號／架構／總顯存／選用卡與拓撲／驅動與 CUDA；Python、PyTorch、Transformers、Triton、kernel 與執行路徑版本；模型 revision 或 digest、config 摘要；階段、模型開關、精度、TF32、optimizer、平行模式、rank、切分、梯度累積與 microbatch；CE backend/chunk、實際 GDN／Attention 路徑；長度與監督摘要、packing／token budget、資料分布；固定長度合成／分布模擬／真實資料方法、暖機與取樣數。

鍵為整個驗證後 context 的 canonical JSON SHA-256（排序鍵、固定分隔符號、禁止 NaN）。任何必要欄位更動都會 miss。`hardware.free_memory_bytes`／`free_bytes`／`available_memory_bytes` 從鍵與儲存內容排除，僅供目前資格檢查。禁止 pickle。

拒絕名為密碼、憑證、原始文本、原始 token、使用者資料或資料路徑的欄位；模型識別不接受本機絕對路徑。這只是防呆，不是通用秘密偵測：呼叫者仍必須只提供摘要，不得傳入 token、使用者 ID、提示、資料內容或路徑。模型 revision 若無法取得，不得用 `unknown` 冒充。

測量必須含來源時間、每步時間、有效與監督 token 數、各卡實測峰值、峰值量測方法與分欄的估算峰值。吞吐由 token 數與中位數步長推導，忽略呼叫者自帶的速率。只有 `passed` 且所有必要數值有限、非負（步長與計數為正）、監督數不超過有效數、峰值卡數正確的紀錄可重用。`peak_estimated_bytes` 不參與資格檢查，資格使用實測峰值加目前安全餘量。

## Plan 整合

`training/trial_cache.py` 依 GPU 識別、拓撲、驅動與套件版本、模型設定、工作負載、實際核心以及 training 和 kai_model 下的 Python 原始碼摘要建鍵。每次仍會建立模型並完成一次暖機更新。只有相同工作量和取樣數的成功紀錄可重用。讀取不到必要環境資訊時走即時測量。Plan 會再檢查各卡峰值與安全餘量，然後重新比較各候選。

## 併發、清理與限制

- 每 key 一個 `<sha256>.json`；同目錄唯一 `.benchmark-cache-*.tmp`，write/flush/fsync 後 `os.replace` 原子替換，最後 fsync 目錄。兩個 writer 競爭最後寫入者勝出，reader 只會看到完整舊或新 JSON。
- `prune()` 只處理 64 位小寫 hex JSON 與本模組的 temp 前綴；先依測量時間過期，再依最舊紀錄限制數量／位元組。毀損紀錄使用 mtime。超過 24 小時（且不短於 TTL）的本模組 temp 才清理，避免刪掉活躍 writer。
- 單檔上限 1 MiB。磁碟錯誤、權限錯誤與競爭均回報，不中斷訓練。符號連結不讀取；清理不會遞迴進入子目錄。
- 無跨目錄鎖、分散式鎖或單 key single-flight；同 key 多程序可能重複量測，但不會產生混合紀錄。
- 時鐘可注入；允許一天未來時鐘偏移。`measured_at` 是 trial 來源時間，不是寫入時間。

## 已執行紀錄

環境：Linux aarch64（Oracle Linux 7）、Python 3.12.16、pytest 9.2.0；共用 venv 另有 PyTorch 2.12.0、Transformers 5.27.1、Triton 3.7.0（僅查版本，測試未 import CUDA/Torch）。

- `tests/test_benchmark_cache.py`：45 passed（0.32s）；含假時鐘、逐欄 key 差異、TTL 邊界、版本／缺欄／負值／NaN／毀損、寫入中斷、磁碟滿／唯讀、兩程序 writer 加 reader 競爭、prune 所有權、fake worker 計數與資格失效。
- 新目錄 demo：cold `measured`（worker，0.003531s）→ 新 cache 物件 `hit`（cache，0.000016s）→ 僅改 CE chunk `measured`（0.000531s）→ force `remeasured`（0.000459s）。worker 總計 3；降低 free VRAM 或 kernel 失效均 `blocked`。
- 第二次 demo：兩個既有候選均 `hit`，只有 force 呼叫 worker（1 次）；命中約 0.000008–0.000018s。
- 以上是 CPU fixture 的實際計時與快取 I/O 資料，**不是 GPU/模型吞吐**，不可作為選 layout 依據。`peak_method` 明確標記 process max RSS 而非 CUDA 峰值。

## 重現

共用開發機僅跑 CPU：

```bash
cd /home/ubuntu/kai-benchmark-cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
/home/ubuntu/kai/.venv/bin/python -m pytest tests/test_benchmark_cache.py -q
/home/ubuntu/kai/.venv/bin/python examples/benchmark_cache_demo.py \
  --directory /tmp/kilo2/kai-benchmark-demo
/home/ubuntu/kai/.venv/bin/python examples/benchmark_cache_demo.py --fields
```

第二次執行 demo 會全部命中；加 `--force` 會重測第一個候選。測試中的雙 writer 是小型 CPU 程序競爭，不是壓測。

可在目標 GPU 連續執行兩次以下命令，觀察快取狀態及環境相同時的重用情形。

```bash
./kai plan cpt --goal throughput --benchmark-cache .cache/kai-trials
```
