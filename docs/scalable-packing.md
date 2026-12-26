# 大規模 Packing 與有界 Epoch Plan

基線：`main@82cd35b19176cd1f757389f1a16916199d057ec1`

分支：`feat/scalable-packing`

## 變更內容

- `training/variable.py` 的 BFD 改用兩個 heap 維護剩餘空間：
  - `fit` 以 `(remaining, bin_index)` 為 min-heap，直接維持 legacy 的 best-fit 與最小 bin 編號決勝。
  - `unfit` 以 remaining 的負值為 max-heap。樣本長度遞減，當門檻下降時再把重新可用的 bin 提升到 `fit`。
  - 每個 bin 同一時間只在一個 heap 中；沒有串列中段 `pop`/`insort`，也不依 token budget 配置 dense array。
- `training/plan_storage.py` 提供緊湊儲存：
  - `UIntVector` 使用 `array('B'/'H'/'I'/'Q')`，保留隨機存取、迭代、切片、sequence 比較與 tuple 相容 hash。
  - `CompactBins` 以 flat sample indices + offsets（CSR）儲存 bins；只在取用時產生該 bin 的 tuple。
  - `RankedGroups` 每個 bin 儲存一個 compact rank，`groups[group][rank]` 仍回傳原本的 nested tuple 結果；group 存取與 metrics 只物化每個 bin 一次，避免 `O(world × bins)` 掃描。
  - 索引使用無符號整數並檢查 64-bit 上限；累計 token、rank workload 與 metrics 仍使用 Python `int`，不會固定寬度溢位。
- `training/token_batching.py::EpochPlanCache` 預設最多保留一份完整 epoch plan。epoch 0 的 `epoch_metrics` 另存成小 dict，不需要為統計資料 pin 住 plan。

## 等價性

`tests/test_packing_scale.py` 在修改前先從基線固定兩組 SHA-256 輸出摘要：

- edge cases：`5fe76dd2b84f028e0a45701fe3044923cf613c7234f73bc6bb407dcd73a21f4e`
- 100 組固定亂數：`d24a8fd90785c806d36586290df6285108d5ffc13899d7f2b65d677eded4133c`

測試另以 frozen legacy 實作逐項比較 bins、groups、rank、epoch/group metrics，覆蓋 epoch 0/1、seed 0/42、shuffle on/off、world 1/2/4、accumulation 1/3，並包含全等長、長尾、零剩餘、超長 singleton、10 萬短樣本與非整除尾批。Token 路徑的 `pack()` 也與 frozen legacy 演算法比較。

## `train.py::plan_for_epoch` 整合示範

本分支不改共用 `training/train.py`。整合者將 `training/train.py` 約 992–1000 行的 dict cache 替換為：

```python
from . import token_batching

batching_policy = token_batching.policy_from_args(args, world)
epoch_plan_cache = token_batching.EpochPlanCache(train, batching_policy, world=world)

# Bound method：關閉 token batching 時回傳 None，與原本的 callable 契約一致。
plan_for_epoch = epoch_plan_cache.get
```

在 batching 啟用分支，`steps_per_epoch = len(plan_for_epoch(0))` 會建立 epoch 0 並填充 `epoch_plan_cache.epoch_zero_metrics`。原本三處 `token_batching.epoch_metrics(plan_for_epoch(0))` 可改為：

```python
epoch_plan_cache.epoch_zero_metrics
```

如此 dry-run、初始 metrics 與後續 summary 都不需要重新規劃或保留 epoch 0。

### 生命週期與上限

- cache 預設 `max_plans=1`；請求新 epoch 時先建好新 plan，再淘汰最舊 plan。
- 訓練迴圈的區域變數 `plan` 在指派新 epoch 時仍可能暫時引用舊 plan，因此邊界瞬間最多同時存在前後兩份；指派完成後若沒有其他參照，舊 plan 立即釋放。
- 已耗盡的 `prepared` generator 會釋放 frame；不要把它、background worker 或額外 list/dict 長期快取。
- 需要完全不在 cache 保留時可用 `max_plans=0`；回傳的 plan 仍由呼叫端持有。
- `tests/test_packing_scale.py` 以 weakref 驗證連跑十輪只淘汰並釋放前一輪，且 epoch-0 metrics 仍可讀取。

## 簽章與相容性整合

實際訓練 signature 目前只記錄 `variable.py` 與 `token_batching.py`。整合者必須在 `training/train.py` 的 batching signature 迴圈加入新模組：

```python
from . import plan_storage

for module in (variable, plan_storage, batching_module):
    path = Path(module.__file__)
    signature['source_sha256'][path.name] = prepare_sft.file_hash(path)
```

需納入簽章/審核的檔案：

- `training/variable.py`
- `training/plan_storage.py`
- `training/token_batching.py`
- 整合者的 `training/train.py`

舊的 packed checkpoint 仍須通過既有 resume 相容性檢查。由於上述 source hash 會變，整合者應在 `training/data_cache_compat.py` 加入** exact old/new hash pair** 的 reviewed bridge；不得 blanket ignore hash，也不得改變 batching policy、seed、資料或 optimizer 欄位。本分支未修改共用 `train.py`、CLI、Plan 決策或 `data_cache_compat.py`。

## 重現命令

所有共享開發機回歸均限制為單執行緒：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python3 -m unittest -v \
  tests.test_variable tests.test_token_batching tests.test_packing_scale \
  tests.test_plan_training
```

具備 PyTorch/training dependencies 的環境重跑第一組命令可涵蓋真實 training resume。
`tests.test_data_cache` 含 process-pool 路徑，僅在獨立整合環境執行：

```bash
python3 -m unittest -v tests.test_data_cache
```

小樣本新舊對照（分開、循序的子程序）：

```bash
python3 evaluation/bench_packing.py --implementation both --check-equivalence \
  --samples 5000 --distribution long-tail --max-length 1024 \
  --token-budget 256 --seed 42 --world 2 --accumulation 2

python3 evaluation/bench_packing.py --implementation both --check-equivalence \
  --samples 2000 --distribution overlong --max-length 512 \
  --token-budget 128 --seed 7 --world 4 --accumulation 3
```

獨立 CPU 環境壓測：

```bash
# 10 萬
python3 evaluation/bench_packing.py --implementation both --check-equivalence \
  --samples 100000 --distribution long-tail --max-length 4096 \
  --token-budget 2048 --seed 42 --world 2 --accumulation 4 \
  --json /tmp/kilo2/packing-100k.json

# 100 萬
python3 evaluation/bench_packing.py --implementation both --check-equivalence \
  --samples 1000000 --distribution long-tail --max-length 4096 \
  --token-budget 2048 --seed 42 --world 2 --accumulation 4 \
  --json /tmp/kilo2/packing-1m.json

# 1000 萬為選配；先確認 RAM 與時間上限
python3 evaluation/bench_packing.py --implementation both --check-equivalence \
  --samples 10000000 --distribution short --max-length 4096 \
  --token-budget 2048 --seed 42 --world 4 --accumulation 4 \
  --json /tmp/kilo2/packing-10m.json
```

基準輸出包含端到端規劃秒數、peak RSS、規劃前後 RSS 增量、每百萬筆增量 MiB、第一個 group 取得時間、填充率、bins/groups/token 數與結果 digest。RSS 讀取前會執行 `gc.collect()` 與 glibc `malloc_trim(0)`，避免把已釋放的 BFD heap/list 當成常駐 plan；peak RSS 則是整個子程序的高水位，可能包含 dataset 建立與規劃期間的瞬峰。`--implementation old` 或 `new` 可單獨執行；`both` 會依次啟動兩個獨立子行程並以 digest 檢查等價。

## 本機實測與限制

環境：Python 3.14.4、Linux aarch64、單執行緒；未安裝 PyTorch，因此 tensor collation、分散式 fallback 與真實 training resume 測試依賴套件而 skip。最終回歸執行 120 tests，90 passed、30 skipped。

小樣本新舊對照（分開、循序的子程序）：

| workload | samples | old/new plan s | old/new peak MiB | old/new first group ms | fill | digest |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| long-tail | 5,000 | 0.026253 / 0.019142 | 23.9 / 25.0 | 0.023 / 0.039 | 0.9992 | 相同 `5bf09e1fb32a…` |
| overlong | 2,000 | 0.013687 / 0.014150 | 24.0 / 25.3 | 0.022 / 0.052 | 0.9988 | 相同 `38c68e9a5968…` |

long-tail 使用 `max-length=1024`、budget 256、world 2、accumulation 2；overlong 使用 `max-length=512`、budget 128、world 4、accumulation 3。兩次結果皆 `equivalent=True`。

小樣本的時間差含有噪音，不能作為加速結論；新版多了 compact 轉換、metadata 驗證與 lazy group 具現化，但在 bin 較多時也避開了 legacy 串列搬移。新版主要目標是大型 bin 集合的常駐 RAM：清理後 retained RSS 增量分別為 103.12 → 71.09 MiB/百萬（long-tail）與 212.89 → 70.31 MiB/百萬（overlong）。peak RSS 可能因規劃期間的暫時配置而不同；即使清理後，RSS 增量仍有 allocator/基線雜訊，不能解讀為穩定的每百萬筆成本。

本機是共享開發機（約 23 GiB RAM、4 CPU），沒有可隔離的壓測環境，因此未執行 10 萬/100 萬/1000 萬的 **benchmark 壓測**；上述命令可在獨立環境重跑。正確性測試包含 10 萬筆短樣本 packing，但大規模時間、peak RSS 與每百萬筆增量記憶體仍屬**未測項目**。
