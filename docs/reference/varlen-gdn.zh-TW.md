# 原生變長 Gated DeltaNet

[Home](../../README.md) · [Variable-length packing](variable-length.zh-TW.md) · [English](varlen-gdn.md)

啟用 packing 後，KAI 會探測 Qwen3.5 Dense 或 MoE 的 Gated DeltaNet。原生路徑對整個實體 row 各執行一次 causal convolution 與 FLA gated-delta-rule。探測未通過時，auto 會依樣本分開呼叫原本的 forward。

## 需求與限制

- 必須預先安裝 CUDA PyTorch、Transformers、`causal-conv1d` 與
  `flash-linear-attention`（或相容的 `fla-core`）。
- causal convolution API 必須接受 `seq_idx`；FLA API 必須接受 `cu_seqlens`、
  `cu_seqlens_cpu` 與 `initial_state`。packed 前向及所需反向必須與同一套已安裝
  算子的隔離呼叫一致。
- packed 輸入不使用 cache，形狀為 `[1, T, hidden_size]`；不支援 padding mask、
  generation cache、FLA graph mode 或 context parallelism。
- `max_seqlen` 必須等於最長樣本。邊界必須從 0 開始、嚴格遞增、結束於 `T`，並與
  選擇性提供的 Python `ranges` 一致。
- 邊界 tensor 是不可變的批次 metadata。PyTorch tensor version counter 不追蹤經由
  `.data` 的就地修改；快取 prepared batch 期間不可使用這種修改方式。
  `torch.inference_mode` 建立的 tensor 沒有 version counter；`prepare` 會建立
  一般、可追蹤版本的衍生 metadata，但不會在這類來源上啟用自動快取。推論批次請
  使用一次 `prepare` 搭配 `prepared_scope`。
- 搭配 packing 時可指定 `--varlen-gdn auto|native|segmented`。只有所有 rank 都支援才會自動啟用原生路徑。

## 快速開始

範例會建立真實的隨機 Qwen3.5 module，不下載權重：

```bash
# CPU：示範 auto 明確退回既有 segmented 路徑。
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m examples.varlen_gdn_integration --device cpu --mode auto

# 獨立 GPU：要求原生 packed 算子，並使用可學習 S0。
.venv/bin/python -m examples.varlen_gdn_integration \
  --device cuda --dtype bfloat16 --mode native --s0
```

若明確要求 native mode 但 probe 失敗，結束碼為 `2`，不會悄悄退回 segmented
路徑。

## Library API

```python
from kai_model import varlen, varlen_gdn

varlen.attach(model)  # 既有 packed／attention wrapper
print(varlen_gdn.attach(model, mode="auto"))  # 或 "native" / "off"

ranges = ((0, 5), (5, 8), (8, 10))
cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=device)
prepared = varlen_gdn.prepare(
    total=10, device=device, cu_seqlens=cu, max_seqlen=5, ranges=ranges)

with varlen_gdn.prepared_scope(prepared):
    output = model(
        input_ids, cu_seqlens=cu, max_seqlen=5,
        kai_seq_ranges=ranges, use_cache=False)
```

單層可呼叫 `forward_packed(module, hidden_states, ...)`，傳入相同邊界與選擇性的
`prepared=`／`capability=`。`prepare` 只複製及驗證一次 CUDA 邊界，建立 `int32`
裝置邊界、供 FLA 使用的 `int64` CPU 邊界，以及 convolution 的 `seq_idx`。
提供 `cu_seqlens_cpu` 可避免 FLA 在每一層把裝置邊界複製到 host。未明確提供
prepared 物件時，metadata 會快取在邊界 tensor 上，供後續層與 checkpoint 重算
沿用；快取鍵包含 tensor 指標與 mutation version。

`attach(model, mode="auto")` 在執行前 probe 每個已 attach 的 GDN 層；不可用時
保留 segmented 路徑。`mode="native"` 會拋出 `NativeGDNUnavailable`；
`mode="off"` 保留既有路徑且不 probe。非 packed 輸入永遠使用原始 class forward。
自動混合精度訓練若在 autocast context 外 attach，請傳入 `dtype=<預期的 autocast dtype>`；
執行期的能力選擇一律使用 projection 的實際 dtype。

## 能力報告

`probe(module, device, dtype, training=True)` 會在實際安裝的算子上執行小型
packed／隔離前向比較；訓練模式也會比較輸入、權重與 recurrent state 反向。報告
包含：

- `available`、`available_forward`、`available_backward`、`validated`；
- `support`：`full`、`forward-only`、`partial`、`none`；內部 `_execute=False`
  preflight 則為 `unvalidated`；
- `actual_operators`、各算子狀態、最大絕對／相對誤差；
- 已安裝版本、專案 pin、API 參數名稱、S0 模式與限制。

缺少套件、只有 CPU 或不支援 API 會回報不可用。OOM、非有限值與致命 CUDA 錯誤
原樣傳播。版本不符會列為限制；是否可用由實際 packed 前反向比較決定，而非
import 或版本檢查。

## 可學習初始狀態

有 `kai_s0` 時，packed 路徑把同一參數展開成 `[N, HV, K, V]`，作為 FLA
`initial_state`。每段都從相同學習值開始，autograd 再把各段梯度累積回同一參數。
沒有 `kai_s0` 時使用 `initial_state=None`，即零初始狀態。樣本之間不傳遞
recurrent state。

## 訓練整合

`training/execution.py` 在模型建立後探測原生 GDN。明確要求 native 而環境不支援時會停止。續跑簽章記錄實際後端和相關來源雜湊。

## 驗證與 benchmark

共用機器上的 CPU 回歸必須使用單執行緒：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest -v tests.test_varlen_gdn
```

測試涵蓋輸出、loss、輸入與所有參數梯度（含 convolution 與 S0）、邊界隔離、
checkpoint 重算、metadata 驗證、probe 分類與 attach 模式；包含 Dense／MoE、
grouped key/value heads、超過一個 FLA chunk 的樣本、autocast dtype 選擇、probe
RNG 保留、inference-mode metadata、generator ranges 與單次解析 fallback 行為。
CUDA 驗收只在有 GPU 時執行；若沒有原生 packed backward 會跳過。

在獨立 GPU 上，以固定 4,096 decoder tokens 比較 1、8、32 樣本及長尾案例：

```bash
.venv/bin/python -m evaluation.bench_varlen_gdn \
  --tokens 4096 --warmup 3 --repeats 20 --s0 \
  --json evaluation/varlen-gdn-benchmark.json
```

`--model` 只接受本機 checkpoint 目錄，不允許 Hub 下載。報告包含首次呼叫、穩態
forward+backward 中位延遲、tokens/s、peak allocated／reserved bytes，以及兩條路徑
的 convolution／GDN 呼叫計數。原生路徑每層必須維持一次呼叫，segmented 呼叫數則
隨樣本數增加。開發機器目前沒有 CUDA 裝置、FLA 或 causal-conv1d，因此 GPU 實測
數據與原生 kernel 驗收仍待執行，本文不宣稱任何加速結果。

### 已記錄的 CPU 驗證

環境：Python 3.12.16、PyTorch 2.12.0+cu130、Transformers 5.27.1、
`torch.cuda.is_available() == False`；未安裝 FLA 或 causal-conv1d。

- `python -m unittest -v tests.test_varlen_gdn`：**33 tests, OK, 5 skipped**
  （CUDA 驗收類別）。
- 既有 `tests.test_varlen tests.test_s0`：**20 tests, OK**。
- CPU auto 離線整合範例：退回 segmented，與隔離 stock forward 的輸出差異為 0。
- 1／8／32 樣本與長尾輸入的 benchmark 分割不變式通過；此機器上 benchmark CLI
  回傳明確的 CUDA 不可用 skip。
