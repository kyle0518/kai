# Linux GPU 訓練環境

[首頁](../../README.zh-TW.md) · [English](environment.md) · **繁體中文**

先照 [README 安裝 uv](../../README.zh-TW.md#1-安裝環境)，再到 KAI 目錄的 Bash 終端機執行下列指令。主機要能看見 NVIDIA GPU；安裝時可自動備妥 Python。若沒有相容的 causal-conv1d 官方 wheel，可使用相符的預編譯 wheel；如要從原始碼編譯，需要含 `nvcc` 的 CUDA 工具組。

```bash
bash training/setup-uv.sh
```

每個 Bash 終端機分開啟用一次：

```bash
source .venv/bin/activate
```

選用的環境檢查（與啟用環境獨立）：

```bash
./kai doctor
```

安裝會自動偵測實際 GPU 環境：`nvidia-smi` 顯示的驅動 CUDA 支援版本、`CUDA_HOME`／`CUDA_PATH`／`nvcc` 指向的已裝工具組，以及現有 Python／PyTorch。目前支援以下固定版本配置：

| 配置 | CPython | PyTorch | Transformers | CUDA wheel |
| --- | --- | --- | --- | --- |
| `primary`（主要） | 3.11／3.12 | 2.12.0 | 5.27.1 | `cu126`、`cu130` |
| `legacy`（相容） | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

兩套配置各自固定其他訓練依賴。相容配置適用於符合條件的 Python 3.10 映像，不代表要向下更換現有主要配置的套件。新建主要配置需要支援 CUDA 12.6 以上的驅動；即使驅動回報 CUDA 13，若實際工具組為 CUDA 12.6 至 12.x，仍優先選 `cu126`。相容配置的 CUDA wheel 則需要驅動支援 CUDA 12.8 以上。沒有相符工具組時，會選支援的 wheel，提示原始碼編譯需要相容工具組。

**相容配置的 packed 核心限制：**Transformers 5.20.2 不啟用 native packed FlashAttention 或 native packed GDN 轉接器。自動模式沿用分段實作；若明確指定 `--varlen-attention native` 或 `--varlen-gdn native`，會清楚回報不支援。一般（非 packed）的 GDN 與注意力仍依硬體實測選擇後端。僅套件可匯入或依賴版本相符，並不代表 CUDA 效能已驗證。

**PyTorch + JupyterLab 等預裝映像：**直接執行相同安裝指令。腳本檢查實際版本，不依賴映像名稱或可能隨時變動的 `latest` 標籤。CPython／Torch／CUDA 配置相符且每張可見 GPU 通過小型 CUDA 運算後，會在專案 `.venv` 建立 overlay，保留原本的 Torch 與 native libraries，只補缺少或版本不符的訓練套件，不改動映像原始套件。自動模式優先沿用相容的既有 `.venv`，其次是相容的預裝映像，否則新建獨立的主要 Python 3.12 環境。已存在而不相容的 `.venv` 不會被默默替換。

- 要求一定沿用映像、不相容就停止且不另行下載 Torch：`bash training/setup-uv.sh --reuse-image`。若原生環境為 Python 3.10.12／PyTorch 2.11.0+cu128，會自動選擇 `legacy`；可加 `--skip-kernels` 略過 GPU 核心安裝。
- 強制獨立安裝：`bash training/setup-uv.sh --no-reuse-image`；可加 `--profile legacy` 獨立安裝 Python 3.10，或加 `--profile primary` 指定主要配置。
- 指定 CUDA wheel：`bash training/setup-uv.sh --cuda-backend cu126`、`--cuda-backend cu128` 或 `--cuda-backend cu130`。指定 wheel 同時選取對應配置；若與明確指定的配置衝突，或驅動不相容，則停止。
- JupyterLab kernel 與 shell Python 不同時，可在 notebook cell 傳入實際 interpreter：

  ```python
  import sys, subprocess
  subprocess.run(["bash", "training/setup-uv.sh", "--image-python", sys.executable], check=True)
  ```

  再執行 `%load_ext training.notebook`、`%kai doctor`；Notebook 會使用專案的 `.venv`。終端機請執行 `source .venv/bin/activate`。

- **舊或已損壞的 `.venv`：**請先退出舊環境，再用 `mv .venv .venv-old`（目的地須尚不存在）保留舊目錄。若要沿用映像，回到原生 Python 執行 `bash training/setup-uv.sh --reuse-image`。不會替換系統 Python 或 PyTorch。
- **先自行編譯 causal-conv1d：**用 `bash training/setup-uv.sh --skip-kernels` 準備選定的固定版本 CUDA 環境，略過核心安裝。有相容工具組／編譯器後，用 `.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse` 編譯，再帶 `--causal-wheel PATH_TO_WHEEL` 完成 setup。只有 CUDA runtime、沒有 `nvcc` 的映像可能可以執行 PyTorch，但不能自行編譯 native extension。
- **跨 GPU 重用 wheel：**保留匯出的 `.whl.json`。固定版原始碼會依實際工具組編譯多種架構，不只本機 GPU；有 `cuobjdump` 時會記錄 wheel 實際含有的 generic CUDA cubin。安裝會檢查可見目標 GPU 並實際執行小型 CUDA 卷積前向、反向及快取更新。相同 major 架構的 CUDA binary 相容性不能跨所有 GPU 世代推論；舊工具組可能沒有編譯新一代 GPU 架構。缺少架構紀錄時，不會只因 Torch ABI 相符就認定可攜；換 GPU 後請再執行 `./kai doctor`。
- **明確選用相符的外部環境：**自行啟用另一個 CUDA 環境後，`./kai setup` 用該環境的 pip 安裝訓練套件，保留原有 Torch。通常建議上方的自動 overlay，不改動原始環境。
- **只在 CPU 開發：**使用 `bash training/setup-uv.sh --cpu`，啟用 `.venv` 後可跑 `./kai --help` 或離線測試；`./kai doctor` 預設仍需要 GPU。

GPU 訓練的完整注意力使用 PyTorch 內建的 SDPA。Gated DeltaNet 必裝套件及預編譯方式，見 [CUDA 訓練加速](../attention.zh-TW.md)。這份 checkout 本身就是命令列工具，不必額外安裝成 Python 套件。

新訓練使用 `./kai`。原有資料與 checkpoint 不會被修改。精確續訓應使用相同的依賴配置與相容的訓練設定；不同配置不保證 optimizer 狀態精確續接。

### Gated DeltaNet 啟動檢查

`doctor`、`bench-train`、`train`、`smoke` 和 `plan` 的 CUDA 短測會共用 GDN 探測流程。首次啟動可能需要先用 CPU 編譯 Triton 候選核心，才會把完整模型載入 GPU。終端會顯示探測階段及可用的平行編譯上限。即使已安裝 causal-conv1d wheel，改變精度或形狀仍可能需要編譯。

預設依 CPU affinity／cgroup 配額、可用 RAM／cgroup headroom，並考慮本機 ranks 與同時 Verify lanes 共用編譯預算。指定 `--gdn-compile-workers N` 可限制每個執行路徑的 worker 上限；設為 `1` 會依序編譯。Inductor 預設使用相同資源預算（保留明確設定的 `TORCHINDUCTOR_COMPILE_THREADS`），native builds 則自動選擇 `MAX_JOBS`。只有尚未快取的不同候選可平行編譯。GPU 仍依序測速並驗證前後向和梯度。

### Cross-entropy 預檢

執行 `./kai doctor --check-ce`，在每張可見 GPU 上比較原生 standard／chunked CE 的 loss 與梯度。CUDA setup 預設會在既有 PyTorch／Triton 環境安裝固定版本的 Liger Kernel；舊環境請重新執行 setup。當 Liger 與 Triton 可用時，Doctor 也會一併探測 fused CE，但套件安裝成功不代表 GPU kernel 已通過驗證。若 fused 是必要後端，請用 `./kai doctor --check-ce --loss-backend fused`，讓核心失敗時直接中止檢查。之後用 `./kai plan cpt --goal throughput --compare-fused` 實測哪些 CE 後端在規劃的 GPU 配置上最快。
