# CUDA 訓練加速

[首頁](../README.zh-TW.md) · [English](attention.md) · **繁體中文**

KAI 的 Qwen3.5-2B 包含 **6 層完整注意力**和 **18 層 Gated DeltaNet**。兩種層用不同的加速方式。[固定模型設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## 完整注意力：CUDA 預設用 PyTorch SDPA

不加參數（`--attention-backend auto`）時，CUDA 訓練走 SDPA，不需要另裝 `flash-attn`。PyTorch 依 GPU、精度、張量形狀和遮罩選擇適用的核心，可能用 FlashAttention，也可能用其他核心；KAI 不強制 Flash。訓練原有的 causal mask 和 padding 設定不變。`--attention-backend eager` 可切回參考實作，`run.json` 記錄實際設定。[PyTorch SDPA 說明](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

### 選用的外部 FlashAttention

標準 CUDA setup 與 `./kai setup` 都會辨識可見 GPU 架構，評估外部 FlashAttention 後端。只在相容時安裝，不會將訓練從 SDPA 自動切換；每個後端會顯示 AVAILABLE（FA2/3 目標 forward/backward 已驗證；FA4 套件可匯入）、UNSUPPORTED（不支援）、SKIPPED（略過）或 FAILED（失敗）。實際啟用前仍要用 GPU 驗證數值與吞吐量。

- FA2 使用固定版 `flash-attn==2.8.3.post2`，支援符合條件的 SM8／SM9（CUDA 12.8 以上亦可考慮 SM100／SM120）。優先使用符合 ABI 的官方 wheel；沒有 wheel 時，使用相容的本機 CUDA 編譯器建置固定版原始碼。FA3 只在 SM90 使用固定的原廠 Hopper 原始碼，不安裝 PyPI 上已撤回的空套件。編譯可能需要較久。
- FA4 使用固定版官方 `flash-attn-4` beta wheel 和 CUTLASS DSL，支援相容的新一代 GPU；驅動程式需支援 DSL 對應的 CUDA 12.9 或 13.1（依 PyTorch CUDA 系列而定）。FA2 和 FA4 共用套件檔案，安裝器保留已安裝的版本，避免互相覆蓋。混合 GPU 環境可為符合條件的卡安裝後端，但訓練所選的每張卡都需相容。
- SM75／T4 與 KAI 目前外部 FA2／FA3／FA4 介面不相容。FA1 不支援目前固定版 Transformers 的介面；另外的 Turing 實作也不支援 Qwen3.5 所需的 256 維 attention head。不會自動裝第三方 Turing fork，SDPA 不需這些套件即可運作。
- `--wheelhouse` 保持完全離線，只安裝符合條件的二進位 wheel；原生 FA2／FA3 wheel 必須能辨識 Torch／CUDA／C++ ABI。保留現有 PyTorch 和訓練套件的固定版本；選用後端失敗不會阻擋必裝 CUDA 依賴。

[FlashAttention 官方硬體支援](https://github.com/Dao-AILab/flash-attention) · [CUTLASS DSL 環境需求](https://docs.nvidia.com/cutlass/4.6.2/media/docs/pythonDSL/quick_start.html)

<a id="delta-net"></a>
## Gated DeltaNet：CUDA 必裝套件

CUDA 安裝流程在 PyTorch 裝好後，會安裝固定版本的 `flash-linear-attention[cuda]`、`causal-conv1d` 和 `liger-kernel`，不會更換已選定的 PyTorch。FLA 與 causal-conv1d 加速的是線性注意力和因果卷積，不是完整注意力的 SDPA。預設安裝的 Liger Kernel 基礎套件提供選用的融合交叉熵、RMSNorm 與 SwiGLU；不會自動啟用。CPU 和 TPU 不安裝這組 CUDA 套件。

新工作使用 `--fused-ops liger` 時，Loop 的兩次訪問皆使用 Liger RMSNorm，原生 MTP predictor 也使用 Liger SwiGLU／RMSNorm。同階段續訓會保留已記錄的舊版覆蓋範圍及 kernel 版本。`--compile block` 在安全情況下合併 mixer 後的純張量運算；GDN／注意力、LastKV 快取處理與 Loop／MTP 排程仍走原生路徑，且保留選擇性 MLP checkpoint 與子模組 hook。請用 Verify 在實際 GPU 上確認吞吐與尖峰顯存；數值與覆蓋檢查通過不代表一定加速。

```bash
bash training/setup-uv.sh
```

在終端機另外啟用環境：

```bash
source .venv/bin/activate
```

選用的環境檢查：

```bash
./kai doctor
```

若已有 CUDA PyTorch 環境，改用 `./kai setup`。安裝器會先核對官方發行清單，有相容的 wheel 才下載；若沒有，就直接編譯固定版原始碼。若需從原始碼編譯 `causal-conv1d`，要有與 PyTorch CUDA 版本相容的工具組（含 `nvcc`）和 C++ 編譯器。離線時用 `--wheelhouse` 提供兩個套件及相關依賴，其中 causal-conv1d 的 wheel 要符合 Python、PyTorch、CUDA 和 C++ ABI。

`doctor` 會確認兩個套件能匯入，並在實際使用的 GPU 上測試前向和反向。訓練也會重新檢查；若某張卡未通過，會印原因並使用 PyTorch 參考路徑。裝好不等於這張卡就一定能用快核心。

若這次必須要快路徑，可加 `--require-gdn-kernels`，任何參與的 GPU 未通過都直接報錯。若要做慢路徑對照，或遇到 CUDA 核心讓當前程序無法繼續，用 `--gdn-kernels off` 在新程序停用選用核心，不影響完整注意力的 SDPA。DDP 各 rank 檢查自己的 GPU，並採用共同可用路徑；`--split-model` 檢查兩張卡。`run.json` 記錄每張卡的路徑、理由和套件版本。完整注意力與 GDN 核心都要保持原設定和相同套件版本才適合精確續跑。

固定版本 FLA 0.6.2 的 CUDA extra 不依賴 causal-conv1d（該依賴屬另一個 conv1d extra）。KAI 分別安裝 causal-conv1d、FLA CUDA 與基礎版 Liger；causal 編譯失敗不會阻擋另外兩項，套件依賴解析也不能偷裝未驗證的 causal-conv1d wheel。安裝器逐項回報、保留成功套件；必裝套件有任一未通過就以非零狀態結束。

### 預先編譯與匯出 causal-conv1d wheel

在 Linux GPU 主機先建立目標固定版本的 Python／CUDA PyTorch 配置，不安裝或編譯 GPU 核心：

```bash
bash training/setup-uv.sh --skip-kernels
```

檢查實際 CUDA 工具組。`nvidia-smi` 顯示驅動支援版本；`nvcc --version` 顯示實際安裝的編譯器版本；`torch.version.cuda` 則是 PyTorch 的 CUDA 版本。CUDA 13.0 PyTorch 需要 CUDA 13 工具組；若缺少就先安裝，並將 `CUDA_HOME` 指向實際工具組目錄。

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

使用剛建立的 Python 編譯（若已有另外一套相符的 CUDA 環境，則使用符合任一受支援配置的 Python）：

```bash
.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
```

使用匯出的 wheel 完成安裝；例如 wheelhouse 只有一個符合的 wheel：

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

腳本會核對 PyPI 原始碼的 SHA-256，再用目前的 PyTorch 編譯。產出包括真正的 `.whl` 和一份 JSON，記錄 Python、PyTorch、CUDA、C++ ABI 及 wheel 雜湊。不會開始訓練，也不會更換 PyTorch。若已備妥固定版原始碼壓縮檔，可用 `--source-archive PATH`。

不同目標環境請分開放。把 wheel 和 JSON 複製到環境相符的 Linux 訓練機，用 `bash training/setup-uv.sh --causal-wheel PATH_TO_WHEEL` 指定 wheel。若已裝好 CUDA PyTorch，可改用 `./kai setup --causal-wheel PATH_TO_WHEEL`。安裝會確認 wheel 與目標環境相容，其他依賴照常安裝；可另外用 `./kai doctor --require-gdn-kernels` 檢查 GPU 核心。這支腳本只匯出 causal-conv1d；若要完全離線用 `./kai setup --wheelhouse ...`，還要準備 FLA 和其他依賴。

[FLA 安裝說明](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d 專案與 wheel](https://github.com/Dao-AILab/causal-conv1d) · [Transformers 的本機核心選擇](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

<a id="cpu-compilation-and-workers"></a>

## CPU 編譯與平行工作

KAI 自動偵測 CPU affinity、容器 CPU 配額及受 cgroup 限制的可用 RAM。本機訓練 ranks 與同時執行的 Verify lanes 共用資源，不會每個程序各自用滿整台主機。

- **causal-conv1d：**固定 1.7.0 原始碼只有 3 個 CUDA 檔案（每個 `nvcc --threads 4`）和 1 個 C++ 檔案，因此最多有 4 個可同時編譯的工作。預設依 CPU、RAM 估算選最大的合理並行數並預留空間。wheel 編譯及 setup 的原始碼編譯都會印出選擇依據。wheel 編譯的 `--jobs N` 優先於環境變數 `MAX_JOBS=N`，兩者都沒指定才自動選擇。
- **FlashAttention 2／3 原始碼編譯：**依實際架構數、CPU 和 RAM 分配 Ninja 的 `MAX_JOBS` 及 nvcc 內部的 `NVCC_THREADS`，可用同名環境變數覆寫。原始碼編譯結果與 ABI/SHA 資料會保留在 FlashAttention 快取（預設 wheelhouse）；相符的已存 wheel、官方預編譯 wheel 或 FlashAttention 4 安裝不走這套原始碼編譯。
- **Triton／GDN 與 Inductor：**支援的 FLA 冷啟動候選編譯依各 rank／lane 的 CPU 和 RAM 自動分配，可用 `--gdn-compile-workers N` 設上限（1 為串行）；GPU 調校仍依序執行。`torch.compile` 的 Inductor 也採同一套資源分配，不固定限制 32 workers；可用 `TORCHINDUCTOR_COMPILE_THREADS` 覆寫。
- **資料準備：**`clean`、`prepare` 按 CPU、RAM 和實際資料量決定 workers，可用 `--jobs N` 覆寫。Tokenizer 會分配每個 rank 的 CPU，並保留 `RAYON_NUM_THREADS` 明確設定。

記憶體需求是排程估算，不是實測峰值。若讀不到有效 RAM，或 RAM 不足以估算單一工作，預設仍只開 1 個工作；可能需要更多 RAM 才能編譯。受控 benchmark 的 CPU 運算執行緒及 I/O／存檔專用 worker 是不同用途，不會一起提高。

## 看加速有沒有用

用相同資料切分、段長、每次更新的批次和模型設定，排除模型載入與第一次核心編譯後，再看 `metrics.jsonl` 中的 `supervised_tokens_per_second` 和 `peak_allocated_per_gpu`。不要把初始化、存檔或網路上傳時間算成 kernel 吞吐，也不必假設切換後一定使用同一種 fused kernel。
