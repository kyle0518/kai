# 有界 CPU 資料預取管線

分支：`feat/data-prefetch`
基線：`82cd35b19176cd1f757389f1a16916199d057ec1`（本機已提交 `main`）

## 範圍與邊界

本分支新增可直接使用的 CPU prefetch 核心、回歸測試、A/B 測速與訓練整合示範，**不修改**共享的 `training/train.py`、CLI、`EpochPlan` 分箱/分配演算法、`distributed.backward`、`data_cache_compat.py` 或既有來源雜湊。

- `depth=0` 是同步基準，不建立執行緒。
- `depth=1/2` 使用一個背景執行緒，有界、保序、可取消。
- 只支援 CPU payload；遇到非 CPU tensor 會以 `PrefetchError` 回到主執行緒。
- 尚未實作 GPU prefetch、pinned memory、copy stream 或 CUDA VRAM 路徑；整合時必須使用獨立開關且預設關閉。
- 未驗證的 MP pipeline 維持同步；不得把背景 prefetch 接到 pipeline 游標或 collective。

## 快速重現

在 worktree 根目錄執行。以下環境只跑單執行緒 CPU 回歸：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python numpy
uv pip install --python .venv/bin/python -r training/requirements-sft.txt

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest -v tests.test_prefetch
.venv/bin/python -m unittest -v tests.test_prefetch tests.test_token_batching tests.test_variable
.venv/bin/python -m evaluation.demo_prefetch_training --depth 2 --layout packed
.venv/bin/python -m evaluation.demo_prefetch_training --depth 1 --layout padded
.venv/bin/python -m evaluation.bench_prefetch --source both --layout all \
  --steps 64 --warmup 4 --samples 320 --read-delay-ms 1.0
```

`demo_prefetch_training.py` 會先跑 depth 0，再跑選定深度，並比較 sample order、每次 loss 與最終權重雜湊；任一不同即失敗。測速程式另會比較所有深度的 loss 與最終權重雜湊。

## API

```python
from training.prefetch import PrefetchRequest, Prefetcher

requests = (
    PrefetchRequest(
        epoch=0,
        group=3,
        rank=1,
        indices=(10, 11),                 # 真實本地樣本的扁平順序
        batches=((10, 11), None),         # None = token-planned 空尾批
        fallback_indices=(0, 1),          # 僅 metadata；必要時由主執行緒讀
        reserve_bytes=32 << 20,           # 單次 fetch 暫存工作集的上界
    ),
)

with Prefetcher(requests, fetch_one_group, depth=2, max_bytes=64 << 20) as prefetcher:
    for item in prefetcher:
        # item.request 保留 epoch/group/rank/indices/batches 來源。
        # 只有主執行緒在這裡推進訓練 attempt、呼叫 optimizer 或 collective。
        train_update(item.value)
```

`PrefetchRequest` 是 frozen dataclass；`indices` 必須等於所有非空 batch 的扁平內容。`None` 與 `()` 分開保留 token-planned 與 legacy 空尾批語意。`fallback_indices` 不會自動被 background 讀取。

### 順序、取消與錯誤

- `take()`／迭代只會依 request 順序交出結果；background 不會超越尚未消費的 request。
- fetch 例外會包成 `PrefetchError`，帶有 `request` 與 `cause`，並在該 request 的位置交回主執行緒。
- `close()` 可重複呼叫；會丟棄未消費 queue 項目、取消後續排程並 join worker。滿佇列不會阻止關閉。未消費的 background error 也會丟棄；`prefetcher.error` 仍可供診斷查詢。
- `close()` 無法強制中斷正在執行的任意阻塞 I/O；它會等待目前 fetch 返回，再取消後續 request。Reader 必須能自行結束目前讀取。
- early stop、pause、例外或跨 epoch 時都應離開 context／呼叫 `close()`；resume 時由已保存的訓練 `attempt` 重建 request，**不要**使用 worker 的排程位置。
- `Prefetcher.consumed` 只表示已由 `take()`／迭代處理（含錯誤）的 request 數，屬於診斷資訊，不是 checkpoint cursor。壞批若走 fail-fast，主執行緒可能不前進 `attempt`，resume 仍必須重讀同一 request。

### 記憶體與統計

`max_bytes` 限制：

1. queue 中 retained raw/tensor payload；
2. 等於 in-flight request 的 `reserve_bytes` 暫存保留量。

`reserve_bytes=0` 時保守地視為 `max_bytes`，因此只允許一個 in-flight request。單一 request 的 reservation 大於 `max_bytes` 時會獨自執行，不會等待只有 consumer 才能釋放的記憶體。若實際量測 payload 大於宣告 reservation，該 request 以 `MemoryError` 失敗，不會發佈超預算資料。

`stats()` 提供：

- `produced`、`consumed`、`queued`、`in_flight`、`outstanding`；
- `queued_raw_bytes`、`queued_tensor_bytes`、`queued_pinned_bytes`；
- `in_flight_reserved_bytes`、`accounted_bytes` 與各 peak；
- `max_queue_depth`、`peak_outstanding`；
- wait p50/p95 所需的 per-request wait 與總時間；
- sync/background/oversized/error 計數與 worker 是否仍存活。

量測是 Python object／container 與 torch storage 的保守估算；tensor view 共用 storage 只計一次。benchmark 另以 `/proc/self/statm` 取樣回報 RSS。`max_bytes` 不包含 request metadata，也不限制已交給主執行緒、由 training 擁有的 payload。

## `training/train.py` 整合簽章

整合者應在取樣區段（目前約 `training/train.py:1541-1599`）接入下列流程；本分支示範檔為 `evaluation/demo_prefetch_training.py`。

1. **預設同步**：新增獨立 CLI 參數，例如 `--data-prefetch-depth`（預設 0）與 `--data-prefetch-max-bytes`。GPU prefetch 尚未存在，不得藉由 CPU 開關隱含啟用。
2. **每 epoch 一個有限 request tuple**：
   - token-planned 單程序：使用 `plan.group_bins(group_index)`；
   - token-planned 多 rank：使用 `plan.rank_bins(group_index, rank)`，只把該 rank 的 bins 放進 request；
   - 為短尾補 `None`，讓所有 rank 的 backward 次數一致；
   - `fallback_indices=plan.bins[0]` 只作 metadata；主執行緒僅在確實有 dummy 時呼叫 `token_batching.fallback_batch`。
3. **legacy fixed rows**：保留 `batches(...)` 的固定切片與 rank shard；空尾批使用 `()`，不可改為 `None`。
4. **background fetch**：只呼叫 `token_batching.materialize_group`（或等價的 rank-local reader）。不可使用全域 RNG、optimizer、distributed collective、training cursor、validation 或 checkpoint。
5. **主執行緒**：保留 `group.numbers`、global supervised-token denominator、fallback materialization、`update()`、LR/MTP schedule、collective 與 attempt 更新。
6. **暫停／例外／early stop**：離開 prefetch context 後才保存或返回；resume 由 `attempt` 與重新建立的 epoch plan 重建 request。
7. **reader thread safety**：`Corpus` 的 shared seek/read cursor 與 `CachedSplit` 的預設 SQLite connection 沒有背景執行緒安全保證。整合時必須使用序列化 reader、每執行緒獨立 reader 或經 review 的連線策略；本分支沒有改寫 reader。

建議 signature 新增欄位（僅在啟用時記錄，避免改變既有 depth-0 checkpoint）：

```python
signature['data_prefetch'] = {
    'schema': 1,
    'depth': args.data_prefetch_depth,
    'max_bytes': args.data_prefetch_max_bytes,
    'device': 'cpu',
}
signature['source_sha256']['prefetch.py'] = prepare_sft.file_hash(Path(prefetch.__file__))
```

`training/data_cache_compat.py` 由整合者統一處理：由於 `train.py` 與 signature 會改變，必須新增 exact reviewed migration，或明確要求新舊 signature 匹配。不可把 depth 0 與 depth 1/2、CPU 與未驗證 GPU 路徑靜態等價化。

## `distributed.backward` 不變契約

本分支沒有修改 `training/distributed.py:119-163`。整合時必須保留：

- token-planned dummy 為 `None`，legacy dummy 為 `[]`；
- dummy 使用真實 deterministic fallback，但 `scale = 0.0`；
- real microbatch 使用 `group.size / global_tokens`；
- denominator 包含 optimizer group 內所有 rank 的真實 supervised tokens，不包含 dummy fallback 副本；
- 所有 rank 執行相同數量的 backward／collective。

`coordinate_prefetch_error(error, group=..., device=...)` 是可選的主執行緒跨 rank 錯誤協調 helper；background 永遠不得呼叫它。

## 實測結果

環境：Python 3.12.16、torch 2.16.0+cpu、NumPy 2.5.5、Linux aarch64；`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`，torch threads=1。整組 benchmark 重複 3 次，每次 4 warmup + 64 measured steps、320 samples、depth 順序 0/1/2；synthetic reader 加 1 ms/sample 人工延遲。下表各時間與吞吐欄為 3 次中位數；`vs depth 0` 為逐次吞吐比值的中位數。

| source/layout | depth | wait p50/p95 ms | step p50/p95 ms | supervised tok/s | vs depth 0 | peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| synthetic/fixed | 0 | 4.804/5.914 | 7.906/9.822 | 47,451.2 | 1.000 | 337.41 |
| synthetic/fixed | 1 | 2.743/5.610 | 6.653/9.466 | 55,097.7 | 1.305 | 341.88 |
| synthetic/fixed | 2 | 0.645/3.217 | 5.729/8.093 | 66,065.4 | 1.421 | 341.88 |
| synthetic/padded | 0 | 1.346/1.678 | 2.731/3.153 | 34,904.3 | 1.000 | 340.22 |
| synthetic/padded | 1 | 0.007/2.153 | 2.262/5.181 | 35,400.2 | 1.388 | 340.22 |
| synthetic/padded | 2 | 0.006/0.719 | 1.710/2.586 | 52,915.6 | 1.470 | 340.13 |
| synthetic/packed | 0 | 1.695/4.080 | 3.853/6.470 | 22,532.1 | 1.000 | 341.14 |
| synthetic/packed | 1 | 0.007/2.097 | 3.096/6.408 | 27,345.6 | 1.224 | 341.18 |
| synthetic/packed | 2 | 0.006/0.170 | 2.510/3.560 | 37,060.5 | 1.645 | 341.19 |
| mmap/fixed | 0 | 0.474/0.917 | 3.221/6.592 | 108,191.0 | 1.000 | 341.43 |
| mmap/fixed | 1 | 0.006/0.008 | 3.443/6.004 | 98,019.5 | 0.891 | 341.50 |
| mmap/fixed | 2 | 0.006/0.007 | 3.727/6.327 | 93,621.1 | 0.830 | 341.54 |
| mmap/padded | 0 | 0.243/2.523 | 3.716/4.971 | 29,658.4 | 1.000 | 341.57 |
| mmap/padded | 1 | 0.006/0.068 | 2.525/5.713 | 32,108.1 | 1.083 | 341.57 |
| mmap/padded | 2 | 0.006/0.735 | 2.792/5.391 | 29,948.9 | 1.010 | 341.47 |
| mmap/packed | 0 | 0.564/1.127 | 2.298/3.522 | 38,723.1 | 1.000 | 341.46 |
| mmap/packed | 1 | 0.007/0.646 | 2.578/5.712 | 32,255.3 | 0.878 | 341.50 |
| mmap/packed | 2 | 0.006/0.008 | 3.503/6.299 | 25,886.1 | 0.993 | 341.52 |

解讀：

- 有明顯 I/O 等待的 synthetic reader，depth 1/2 中位數吞吐提升約 1.22–1.65×；depth 2 不保證每次都優於 depth 1。
- 真實 mmap reader 在暖 page cache、Python collate 與單執行緒 GIL 競爭下沒有穩定收益；fixed 與 packed 在中位數上沒有加速，padded 也接近持平。這是本版重要的限制，不能宣稱通用加速。
- 3 次都存在單次波動；例如 synthetic/packed depth 2 的比值範圍為 1.407–1.925，而 mmap/fixed depth 2 為 0.722–1.037。應依實際 reader 與資料集 profile 後再決定是否啟用。
- 所有 run 的 loss 序列與最終權重 SHA-256 均與 depth 0 完全一致，close 後沒有殘留 worker。

depth 2 的記憶體／queue 中位數（synthetic 值；mmap 僅 fixed raw 為 1,724 bytes、padded tensor 為 9,312 bytes，其餘相同）：

| layout | peak accounted bytes | peak raw bytes | peak tensor bytes | queue max / peak outstanding |
|---|---:|---:|---:|---:|
| fixed | 224,668 | 1,722 | 37,248 | 2 / 2 |
| padded | 62,941 | 1,370 | 9,280 | 2 / 2 |
| packed | 65,887 | 3,804 | 12,770 | 2 / 2 |

pinned bytes 與 extra VRAM 均為 0（未實作 GPU 路徑）。`max_bytes=64 MiB` 下實際 peak accounted 低於 225 KiB；這不代表可將預算無條件縮小，因為 reservation 必須覆蓋 reader 的暫存工作集。

## 已驗證與未驗證

已驗證：

- `tests.test_prefetch tests.test_token_batching tests.test_variable` 共 54 項 CPU 回歸全數通過（0 skipped）；
- depth 0/1/2 順序、request metadata、單一 worker、執行緒不殘留；
- CPT/SFT、padded/packed collate 的型別、順序、labels、mask、positions、dtype；
- fixed-row loss／gradient／weight、bad-batch resume；
- `None`／`[]` 空尾批、fallback 零權重與 real token scale；
- 慢讀、滿佇列 close、early stop、pause exception、跨 epoch discard；
- raw/tensor/storage 去重、in-flight reservation、oversized 無死鎖；
- 單一整合 demo 的 depth 0 與 depth 1/2 精確 loss／權重一致性；
- synthetic 與 mmap A/B benchmark 可執行。

未驗證／不在本分支：

- 多程序 DDP/FSDP2 真實啟動；
- CUDA/GPU prefetch、pinned memory、copy stream、VRAM；
- MP pipeline 非同步路徑；
- 大型壓縮資料集、真實 SQLite reader 的背景執行緒安全；
- 完整 Qwen 模型端到端吞吐。

## 限制

- benchmark 的 synthetic delay 與 mmap 工作負載用於驗證管線與相對趨勢，不代表真實模型或真實資料集的絕對吞吐。
- shared 開發機的 timing 會有噪音；應重複多次並比較 loss／權重等價性，不把單次百分比當承諾。
- 單一 fetch 大於 `max_bytes` 時允許超過預算獨自執行；這是為避免死鎖，不代表硬性記憶體上限。
- `close()` 等待目前 fetch 完成；reader 必須避免無限阻塞。
