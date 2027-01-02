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

### 環境選擇

安裝會自動偵測實際 GPU 環境：`nvidia-smi` 顯示的驅動 CUDA 支援版本、`CUDA_HOME`／`CUDA_PATH`／`nvcc` 指向的已裝工具組，以及現有 Python／PyTorch。目前支援以下固定版本配置：

| 配置 | CPython | PyTorch | Transformers | CUDA wheel |
| --- | --- | --- | --- | --- |
| `primary`（主要） | 3.11／3.12 | 2.12.0 | 5.27.1 | `cu126`、`cu130` |
| `legacy`（相容） | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

兩套配置各自固定其他訓練依賴。相容配置適用於符合條件的 Python 3.10 映像，不代表要向下更換現有主要配置的套件。新建主要配置需要支援 CUDA 12.6 以上的驅動；即使驅動回報 CUDA 13，若實際工具組為 CUDA 12.6 至 12.x，仍優先選 `cu126`。相容配置的 CUDA wheel 則需要驅動支援 CUDA 12.8 以上。沒有相符工具組時，會選支援的 wheel，提示原始碼編譯需要相容工具組。

**相容配置的 packed 核心限制：**Transformers 5.20.2 不啟用 native packed FlashAttention 或 native packed GDN 轉接器。自動模式沿用分段實作；若明確指定 `--varlen-attention native` 或 `--varlen-gdn native`，會清楚回報不支援。一般（非 packed）的 GDN 與注意力仍依硬體實測選擇後端。僅套件可匯入或依賴版本相符，並不代表 CUDA 效能已驗證。

**PyTorch + JupyterLab 等預裝映像：**腳本檢查實際版本，不依賴映像名稱或可能隨時變動的 `latest` 標籤。CPython／Torch／CUDA 配置相符且每張可見 GPU 通過小型 CUDA 運算後，會在專案 `.venv` 建立 overlay，保留原本的 Torch 與原生函式庫，只補缺少或版本不符的訓練套件，不改動映像原始套件。

- **自動（預設）：**優先沿用相容的既有 `.venv`，其次是相容的預裝映像；無法沿用時才建立獨立的主要 Python 3.12 環境（除非另行指定配置或 CUDA wheel）。自動模式可能依已裝的相容工具組選擇 CUDA wheel。不會默默替換已存在但不相容的 `.venv`。
- **強制沿用：**`bash training/setup-uv.sh --reuse-image` 要求沿用相容的映像式 `.venv` 或建立 overlay；無法沿用即停止，不會改為安裝其他 Torch。Python 3.10（含 3.10.12）／PyTorch 2.11.0+cu128 會自動選擇 `legacy`。其他依賴仍可能需要下載，原生套件也可能需要編譯。即使已安裝的工具組不符合映像的 CUDA build，強制模式仍保留該相容映像；此時需使用相符的編譯工具或預編譯 wheel。
- **獨立安裝：**`bash training/setup-uv.sh --no-reuse-image`。若已有映像式 `.venv`，請先將它移走。可加 `--profile legacy` 獨立安裝 Python 3.10，或加 `--profile primary` 指定主要配置。
- **指定參數：**`--profile primary`／`--profile legacy` 和 `--cuda-backend cu126`／`cu128`／`cu130` 適用 README 三種路線。指定 wheel 同時選取對應配置；若與明確指定的配置衝突，或驅動不相容，則停止。
- **Jupyter：**請從映像原本的 Python 環境執行 setup。若 Jupyter kernel 與 shell Python 不同，可以在建立 overlay 時指定實際使用的直譯器：

  ```python
  import sys, subprocess
  subprocess.run(["bash", "training/setup-uv.sh", "--image-python", sys.executable], check=True)
  ```

  可加上 `--reuse-image` 要求強制沿用。再執行 `%load_ext training.notebook`、`%kai doctor`；Notebook 會使用專案的 `.venv`。終端機請執行 `source .venv/bin/activate`。

- **舊或已損壞的 `.venv`：**停止使用舊環境的工作，若已啟用該環境請先退出，並保留舊環境作為備份，不必刪除：

  ```bash
  mv -T -n -- .venv .venv-old
  ```

  即使 PyTorch 版本相符，強制沿用仍會拒絕既有的獨立 `.venv`，也不會替換不相容或損壞的映像式環境。若 `.venv-old` 已存在，請另選尚未使用的名稱；此指令不會覆蓋它或將舊環境移入其中。回到映像原本的 Python 後再執行強制沿用的指令。C 路線兩次 setup 之間不要移走新環境。

- **明確選用相符的外部環境：**自行啟用另一個 CUDA 環境後，`./kai setup` 用該環境的 pip 安裝訓練套件，保留原有 Torch。通常建議上方的自動 overlay，不改動原始環境。
- **只在 CPU 開發：**使用 `bash training/setup-uv.sh --cpu`，啟用 `.venv` 後可跑 `./kai --help` 或離線測試；`./kai doctor` 預設仍需要 GPU。

### wheel 安裝與匯出

請依 [README 的三種安裝路線](../../README.zh-TW.md#1-安裝環境)操作。

- **A（預編譯 wheel）：**必須符合目標平台、Python ABI、PyTorch build、CUDA build 與 C++ ABI；主要配置和相容配置的 wheel 不可互換。萬用字元須恰好符合一個 wheel，否則指定確切檔名。KAI 匯出的 wheel 就算被改名或放在唯讀目錄也能用；安裝程式會檢查檔案內容並以暫存檔名安裝。有對應的 `.whl.json` 時一起保留，以驗證校驗碼與 CUDA 架構紀錄。
- **B（直接安裝）：**安裝 CUDA 必裝套件（含固定版 Liger Kernel），並偵測相容的外部 FlashAttention 後端。若沒有相容的 causal-conv1d wheel，會用本機 `nvcc` 編譯原始碼。強制沿用不會略過編譯需求；若映像缺乏相容編譯工具，可改走 A。
- **C（自行編譯）：** `--skip-kernels` 會備妥固定版本的 CUDA 環境，但不安裝或編譯 GPU 核心。確認下方編譯工具鏈後，用備妥的 Python 編譯：

  ```bash
  .venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
  ```

  再執行 setup，以 `--causal-wheel` 指向匯出的 wheel；沿用相同的 `.venv`、配置、CUDA wheel 與映像沿用模式，以安裝其餘套件而不重新編譯 causal-conv1d。編譯會依可用 CPU、RAM 與容器配額自動選擇合理的並行數，可用 `--jobs N` 或 `MAX_JOBS=N` 覆寫。詳見 [CPU 編譯設定](../attention.zh-TW.md#cpu-compilation-and-workers)。在映像式 overlay 中，wheel 編譯器會使用備妥的直譯器並保護原有 Torch 與原生套件，不要改用系統或 Notebook 的 Python。

- **跨 GPU 重用 wheel：**將匯出的 `.whl` 及對應的 `.whl.json` 一起存到持久儲存。固定版原始碼會依實際工具組編譯多種架構，不只本機 GPU；有 `cuobjdump` 時會記錄 wheel 實際含有的 generic CUDA cubin。安裝會檢查可見目標 GPU 並實際執行小型 CUDA 卷積前向、反向及快取更新。相同 major 架構的 CUDA binary 相容性不能跨所有 GPU 世代推論；舊工具組可能沒有編譯新一代 GPU 架構。缺少架構紀錄時，不會只因 Torch ABI 相符就認定可攜；換 GPU 後請再執行 `./kai doctor`。

**三種路線均適用：**若某項 CUDA 必裝套件失敗，安裝器仍會嘗試不依賴該項目的其他套件，最後逐項顯示 READY、FAILED 或 SKIPPED。causal-conv1d 編譯失敗也不會阻擋 FLA 與 Liger 安裝。成功的套件會保留；所有必裝套件通過各自檢查前，setup 仍會以非零狀態結束。

**FlashAttention 2／3 持久化 wheel：** setup 若需原始碼編譯，先匯出 wheel 與 JSON 至 checkout 的 `wheelhouse/`，再安裝同一個 wheel。之後 setup 優先重用完全相符的已存成果，再考慮官方 wheel 或重新編譯。也可事先匯出而不安裝：

```bash
.venv/bin/python -m training.build_flash_attention_wheel --backend fa2 --output wheelhouse
# 相容 Hopper GPU 改用 --backend fa3。
```

請保留 wheel 原始檔名及同名 `.whl.json`。資料會記錄精確 Torch/CUDA/C++ ABI、CPython ABI 與版本、目標 GPU 架構、固定原始碼、nvcc、SHA-256，並在 cuobjdump 可用時記錄實際 cubin。沒有 cubin 證據不等於 GPU 已驗證；setup 安裝後會實測目標 forward/backward。只裝好套件、沒有保存 wheel 時，不代表可回復原 wheel；要保存需明確預編譯。用 `--flash-wheel PATH_TO_WHEEL`（可與 `--causal-wheel` 同時指定）安裝指定的 KAI FA2/3 wheel 與相符 manifest；依 wheel METADATA 判斷後端、驗證 SHA-256、精確 ABI 和目標架構、暫存原始位元組，並實測 GPU forward/backward。不相容或安裝失敗會使 setup 失敗，不會改選其他 FlashAttention 後端或重新編譯。省略該明確選項則使用自動模式。setup 的 `--flash-wheelhouse DIR` 可指定 FlashAttention 專用的快取及輸出目錄，其他依賴照常安裝；既有 `./kai setup --wheelhouse DIR` 仍為完全離線路徑，須備齊所有必要 wheel。編譯沿用 Ninja 自動偵測／修復及 CPU/RAM 設定；FA4 仍只安裝預編譯版本，失敗不會自動重試。

### CUDA Toolkit

從原始碼編譯需要真正安裝含相容 `nvcc` 的 CUDA 工具組和 C++ 編譯器。`nvidia-smi` 顯示的 CUDA 版本是驅動支援版本，不代表本機已安裝該版本的編譯工具。編譯前確認剛備妥的環境：

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

請使用與該環境 PyTorch CUDA build 相符的工具組（`cu126`：CUDA 12.6、`cu128`：CUDA 12.8、`cu130`：CUDA 13.0）。編譯器檢查要求相同 CUDA 主要版本，且至少達到 PyTorch CUDA 的次版本。必要時將 `CUDA_HOME` 指向實際安裝的工具組目錄。自動安裝可能依編譯工具組選擇 CUDA wheel；強制沿用則保留相符映像原本的 CUDA build。僅有 CUDA runtime 的映像可能通過 PyTorch 檢查，但不能編譯 CUDA 擴充套件；如無法備妥編譯器，請改用相符的預編譯 wheel。

開始編譯之前，可以使用 Doctor 檢查原生編譯工具鏈：

```bash
./kai doctor --toolchain
./kai doctor --toolchain --compile-probe
```

第二個指令也會短暫編譯並連結小型測試，檢查是否缺少 CUDA 開發標頭檔或函式庫，但不執行 GPU 程式。診斷不會安裝或變更系統套件，而且尚未安裝 GPU 核心時也可使用。僅 `nvcc` 版本相容或編譯測試通過，不代表 PyTorch 擴充套件 ABI 與 GPU 執行已驗證；請完成 setup 並執行一般 Doctor。應使用支援安全 tar 解封裝的已修補 Python 版本，不要關閉相關安全保護。

**Ubuntu 22.04 x86_64 找不到 `nvcc`？** 請從 NVIDIA 官方套件庫安裝指定版本且只含 Toolkit 的套件，不要直接安裝發行版未指定版本的 `nvidia-cuda-toolkit`（可能裝到不相符的 CUDA 版本）。先設定 NVIDIA 套件庫一次（若已設定，可略過前兩行）：

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

依剛備妥環境的 `torch.version.cuda` 選擇下列**其中一組**，不要依驅動回報的 CUDA 版本安裝。管理平台或預裝映像中，請先查看被鎖定（hold）的套件，並模擬安裝所選版本（以 CUDA 12.8 為例，其他版本請替換成對應套件）：

```bash
apt-mark showhold
apt-get -s install cuda-toolkit-12-8 build-essential
```

下列完整 Toolkit 安裝流程只適用於沒有套件衝突的環境。平台可能將 cuBLAS、cuDNN 或 NCCL 等 runtime 函式庫鎖定在較舊的修補版本。若模擬安裝回報依賴衝突，或準備更換平台保護的 runtime 套件，請停止；不要解除 hold、強制升級或向下更換平台函式庫。請管理員提供與現有 runtime 相容的 compiler／development 套件，或改用相符的預編譯 wheel（A 路線）。

若完整 Toolkit 與既有 runtime 套件衝突，可在編譯工具鏈檢查失敗時查看 Doctor 提供的 Ubuntu 排錯提示。其中包含針對 compiler／development 套件的唯讀 apt 模擬，並依已安裝 runtime 的版本產生候選版本。請查看所產生的 `apt-cache policy` 與 `apt-get -s ... --no-install-recommends --no-remove` 指令。安全的模擬結果必須是零升級、零移除（包含相依套件及降級），而且候選版本必須確實存在。模擬成功不代表已完成安裝或編譯。

**CUDA 12.8（相容配置 PyTorch 2.11.0+cu128）**

```bash
sudo apt-get install cuda-toolkit-12-8 build-essential
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 12.6（主要配置 PyTorch 2.12.0+cu126）**

```bash
sudo apt-get install cuda-toolkit-12-6 build-essential
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 13.0（主要配置 PyTorch 2.12.0+cu130）**

```bash
sudo apt-get install cuda-toolkit-13-0 build-essential
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

這些指定版本的 Toolkit 套件不包含 NVIDIA 驅動程式，也不會替換映像中的 PyTorch。此處不要安裝包含驅動程式的 `cuda` 套件。請在設定環境變數的同一個 shell 裡執行編譯（Notebook 中不同的 shell 指令不會互相繼承 `export` 的設定）。如無管理權限，請使用相容的預編譯 wheel 或請管理員安裝 Toolkit；其他 Linux 發行版請參考 NVIDIA 官方安裝指南：[CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html)、[CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-installation-guide-linux/index.html)、[CUDA 13.0](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html)。

### 環境檢查

每次開新的 Bash 終端機時啟用環境一次。若 Notebook 每行指令都另開 shell，則直接使用 `.venv/bin/python`。

在 Jupyter／Kaggle 的 KAI checkout 中，每次啟動 Notebook 核心只需執行一次 `%load_ext training.notebook`，之後 cell 可直接用 `%kai doctor` 或 `%kai verify cpt --kai`。CLI 參數相同，執行中保留即時 log，成功後改成結構化報告。詳見 [Notebook CLI 說明](../reference/cli-reference.zh-TW.md#train)。

若執行 Doctor，看到 `GPU environment checks passed` 代表環境預檢通過。若要驗證 Gated DeltaNet 加速核心也能實際運作：

```bash
./kai doctor --require-gdn-kernels
```

到其他 GPU 機器上做可攜帶的訓練驗收時，執行：

```bash
./kai doctor --gpu-smoke --output gpu-smoke.json
```

這個指令除了環境預檢，還會在每張可見 GPU 上用本機構建的小型 Qwen3.5 執行 forward／backward／optimizer update，以及 checkpoint 儲存／載入／resume 一致性檢查。不會下載模型權重、讀取資料集、使用 API key 或存取網路。加 `--check-ce` 可一併檢查 CE backend；只做基本 update 可用 `--gpu-smoke tiny`。失敗時會以非零狀態結束，並把包含失敗項目的 JSON 報告以原子方式寫入指定檔案。

到目標 GPU 主機後，可另外執行獨立硬體回歸，不必跑正式訓練：

```bash
./kai doctor --gpu-tests --json gpu-tests.json
```

使用小型本機測試模型及合成資料，不下載模型權重或資料集。Doctor GPU tests 與 Verify 預設沒有總時間上限，會嘗試預設範圍內的相容項目。可以只選需要的群組（例如 `--gpu-tests transfer ce parallel`），也可以選填 `--budget-seconds N` 明確限制總時間。獨立的 `--timeout N` 無進度保護會停止卡住的程序（預設 900 秒）。`partial` 表示有測試被跳過，**不代表所有 GPU 測試通過**；失敗、逾時或完全沒有通過的測試會回傳非零。若要比較 CPT 執行優化的 loss、梯度、顯存峰值與吞吐量，使用 `./kai verify cpt --json verify.json`（預設測相容執行優化；獨立多卡策略需選用 `--checks parallel`），詳見[消融驗證指南](verify.zh-TW.md)。

本機也可以用 CPU 驗證這個工具本身：

```bash
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
```

GPU 訓練的完整注意力使用 PyTorch 內建的 SDPA。Gated DeltaNet 必裝套件及預編譯方式，見 [CUDA 訓練加速](../attention.zh-TW.md)。這份 checkout 本身就是命令列工具，不必額外安裝成 Python 套件。

新訓練使用 `./kai`。原有資料與 checkpoint 不會被修改。精確續訓應使用相同的依賴配置與相容的訓練設定；不同配置不保證 optimizer 狀態精確續接。

### Gated DeltaNet 啟動檢查

`doctor`、`bench-train`、`train`、`smoke` 和 `plan` 的 CUDA 短測會共用 GDN 探測流程。首次啟動可能需要先用 CPU 編譯 Triton 候選核心，才會把完整模型載入 GPU。終端會顯示探測階段及可用的平行編譯上限。即使已安裝 causal-conv1d wheel，改變精度或形狀仍可能需要編譯。

預設依 CPU affinity／cgroup 配額、可用 RAM／cgroup headroom，並考慮本機 ranks 與同時 Verify lanes 共用編譯預算。指定 `--gdn-compile-workers N` 可限制每個執行路徑的 worker 上限；設為 `1` 會依序編譯。Inductor 預設使用相同資源預算（保留明確設定的 `TORCHINDUCTOR_COMPILE_THREADS`），native builds 則自動選擇 `MAX_JOBS`。只有尚未快取的不同候選可平行編譯。GPU 仍依序測速並驗證前後向和梯度。

### Cross-entropy 預檢

執行 `./kai doctor --check-ce`，在每張可見 GPU 上比較原生 standard／chunked CE 的 loss 與梯度。CUDA setup 預設會在既有 PyTorch／Triton 環境安裝固定版本的 Liger Kernel；舊環境請重新執行 setup。當 Liger 與 Triton 可用時，Doctor 也會一併探測 fused CE，但套件安裝成功不代表 GPU kernel 已通過驗證。若 fused 是必要後端，請用 `./kai doctor --check-ce --loss-backend fused`，讓核心失敗時直接中止檢查。之後用 `./kai plan cpt --goal throughput --compare-fused` 實測哪些 CE 後端在規劃的 GPU 配置上最快。
