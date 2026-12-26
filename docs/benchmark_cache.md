# Benchmark trial cache

本分支只新增可獨立交付的儲存模組、CPU 測試與整合示範；未修改 `training/plan_training.py`、`training/plan_benchmark.py`、`training/train.py`、CLI、`data_cache_compat.py` 或來源雜湊。預設 Plan 決策與訓練流程不變。

起點：`main` commit `82cd35b19176cd1f757389f1a16916199d057ec1`。工作樹：`/home/ubuntu/kai-benchmark-cache`，分支：`feat/benchmark-cache`。共享 `/home/ubuntu/kai` 的既有未提交變更未讀取內容、未修改、未複製。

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

## 整合位置與待補欄位

以下行號以起點 `82cd35b1` 為準：

1. **查詢點**：`training/plan_training.py:375-379`，`plan_benchmark.worker_command(...)` 之前。先組 context、`lookup`；命中仍須重新跑 `detect()`、VRAM/安全餘量、precision/parallel/NCCL/Muon 資格、CE/GDN/Attention kernel probe 與現有相容性檢查。
2. **寫入點**：`training/plan_training.py:391-397`，assemble 單一 run report 之後。只存 `timing['status'] == 'passed'` 的紀錄。不要快取 `select_trial()` 的贏家或 `near_tie`／DDP 推薦。
3. **實際路徑與峰值**：`training/plan_benchmark.py:402-450`。目前 marker 只有 `step_seconds`、`tokens_per_step`。需在 `train.create_model()` 後取得 `hw` 中的 attention/GDN 資訊，量測每張卡峰值並與方法、有效／監督 token 數一起輸出 marker；`worker_command()` 已能展開新的 JSON 欄位。
4. **目前顯存**：每次命中呼叫 `plan_training.detect()`，不能用 cached report 的 `free`。未知即資格失敗。
5. **顯示**：在 `compare_layouts()` 的進度／report 顯示 `hit`、`expired`、`miss`、`version_mismatch`、`corrupt`、`blocked`、來源時間與年齡；保留目前無 cache 的決策路徑作為 fallback。

### Plan 已提供或可推導

- GPU 名稱、總顯存、選用卡：`detect()`／`layout_report()`（`plan_training.py:75-93,671-679`）。
- stage、model/architecture 與模型開關、precision、TF32、optimizer、平行模式、CE policy、microbatch：trial payload（`:334-374`）。
- rank 數、sharding、梯度累積：由 mode 與 `microbatches_per_step` 推導（`:320-321,390-397`）。這裡是 trial 的 accumulation，不是 projected training accumulation。
- 模型 config：`budget['config']`；目前 synthetic worker 的目標 token 數固定為每例 `max_length - 1`（`plan_benchmark.py:385-400,448-450`）。revision 由 `model_budget()` 回傳。
- CE backend/chunk：`linear_ce`；Attention 目前 worker 明確使用 `sdpa`；暖機與取樣數為 `WARMUP`／`SAMPLES`。

### 待整合者補齊（不可用假值代替）

- GPU architecture／compute capability、NVLink/PCIe/P2P 拓撲、NVIDIA driver、runtime CUDA（現有 `torch.version.cuda` 是 wheel build，不是完整 runtime 身分）。
- Python、Transformers、Triton 版本；`qwen.gdn_kernel_versions()`、Liger 版本與其他 kernel 版本；實際 GDN dispatch（`train.create_model()` 的 `hw` 目前未由 worker 回傳）。
- 執行路徑／方法版本與來源雜湊；本地模型若無 revision 需提供權重／config digest，不可存路徑。
- 每卡**實測**峰值與量測方法（目前 `layout.peaks` 只是估算，不可冒充实测）；有效／監督 token 計數。
- 分布模擬／真實資料的分布摘要與 packing 實際執行情況。現有 synthetic worker 固定長度、不使用 packed kernels；planned `result['batching']` 不可直接冒充 measured workload。
- 重新資格檢查與相容性回呼。`data_cache_compat.py` 的 checkpoint resume 遷移不是 benchmark cache 的相容性檢查，不可繞過或宣稱已接入。

## 來源簽章建議

將以下來源內容的 SHA-256（路徑 + bytes）加入 `software.execution_version` 或獨立的簽章欄位；修改任一執行依賴都應 miss：

- `training/plan_training.py`、`training/plan_benchmark.py`、`training/benchmark_cache.py`（鍵／序列化版本另計）。
- `training/train.py`、`training/precision.py`、`training/distributed.py`、`training/fsdp2.py`、`training/mp_pipeline.py`、`training/full.py`、`training/qwen.py`、`training/acceleration.py`、`training/token_batching.py`、`training/optimizer_mix.py`、`training/arguments.py`。
- `kai_model/ce.py`、`kai_model/loss_config.py`、`kai_model/projection.py`、`kai_model/forward.py`、`kai_model/varlen.py`、`kai_model/architecture.py`、`kai_model/architecture_config.py`、`kai_model/dual_loop.py`、`kai_model/loop_lora.py`、`kai_model/mtp.py`、`kai_model/mtp_config.py`、`kai_model/ple.py`、`kai_model/ple_config.py`、`kai_model/s0.py`、`kai_model/gated_residual.py`、`kai_model/block_attnres.py`。

共用來源雜湊與相容性政策由整合者統一接入；本分支不修改 `data_cache_compat.py`，也不更動 `train.py` 的現有簽章。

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

GPU 真實 worker 與多卡整合尚未執行，需在獨立 GPU 環境重跑：

```bash
# 先依專案 README 建立 pinned CUDA/PyTorch 環境。
./kai plan cpt --device cuda --goal throughput --model <pinned-model> \
  --data <private-training-data> 2>&1 | tee /tmp/kilo2/plan-cache-integration.log
```

此命令目前走原有 Plan，只有整合者接入 lookup/store 後才會使用本快取。不得在共用開發機執行大型壓縮、多程序壓測或 GPU trial。實際 GPU 吞吐、每卡峰值、NVLink 拓撲與跨程序命中加速比均為 **not run**；本分支沒有大型測速產物或資料集。
