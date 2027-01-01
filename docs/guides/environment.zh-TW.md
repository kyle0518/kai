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

腳本會建立專案專用的 Python 3.12 環境，只選用 PyTorch 已發布的 wheel：`nvidia-smi` 回報 CUDA 13.0 以上就裝 CUDA 13.0 版；回報 12.6 至 12.9 就裝 CUDA 12.6 版。若回報 12.5 或更舊，請先更新驅動。安裝不會默默改成 CPU 版。[PyTorch 官方套件對照表](https://pytorch.org/get-started/previous-versions/#v2120)

- **用了錯的 Python：** `./kai doctor` 會印出 Python 路徑。啟用後應指向 `.venv/bin`，版本為 3.12。開新終端機就再跑 `source .venv/bin/activate`。若筆記本每行指令都另開 shell，可直接執行 `.venv/bin/python kai doctor`。
- **舊或已損壞的 `.venv`：** 用 `mv .venv .venv-old` 保留舊目錄，再重新安裝。不會替換系統的 Python 或 PyTorch。
- **先自行編譯 causal-conv1d：** 用 `bash training/setup-uv.sh --skip-kernels` 建立 Python 3.12 及固定版本 CUDA PyTorch，略過核心安裝程式。有相容的實際 CUDA 工具組／編譯器後，用 `.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse` 編譯，再帶 `--causal-wheel PATH_TO_WHEEL` 完成 setup。`nvidia-smi` 顯示驅動支援版本，不代表已安裝 `nvcc`。
- **另外已有可用的 CUDA 環境：** 啟用該環境後，在 KAI 專案內用 `./kai setup` 安裝訓練套件，不替換已有的 PyTorch。這個替代方式需要 Python 3.11 以上與可用的 pip；使用標準 uv 流程後不需要再執行。
- **只在 CPU 開發：** 使用 `bash training/setup-uv.sh --cpu`，啟用 `.venv` 後可跑 `./kai --help` 或離線測試；`./kai doctor` 仍會要求 GPU。

GPU 訓練的完整注意力使用 PyTorch 內建的 SDPA。Gated DeltaNet 必裝套件及預編譯方式，見 [CUDA 訓練加速](../attention.zh-TW.md)。這份 checkout 本身就是命令列工具，不必額外安裝成 Python 套件。

新訓練使用 `./kai`。原有資料與 checkpoint 不會被修改；若要使用舊檔，請用產生它們的 Git 版本，或重新準備資料並開新的訓練。

### Gated DeltaNet 啟動檢查

`doctor`、`bench-train`、`train`、`smoke` 和 `plan` 的 CUDA 短測會共用 GDN 探測流程。首次啟動可能需要先用 CPU 編譯 Triton 候選核心，才會把完整模型載入 GPU。終端會顯示探測階段及可用的平行編譯上限。即使已安裝 causal-conv1d wheel，改變精度或形狀仍可能需要編譯。

預設依 CPU 綁定、容器配額和本機訓練程序數估算每個程序可用的 worker，指定 `--gdn-compile-workers 2` 可以限制上限。設為 `1` 或 Triton 不支援平行預編譯時會依序編譯。只有尚未快取的不同候選可平行編譯。GPU 仍依序測速並驗證前後向和梯度。

### Cross-entropy 預檢

執行 `./kai doctor --check-ce`，在每張可見 GPU 上比較原生 standard／chunked CE 的 loss 與梯度。CUDA setup 預設會在既有 PyTorch／Triton 環境安裝固定版本的 Liger Kernel；舊環境請重新執行 setup。當 Liger 與 Triton 可用時，Doctor 也會一併探測 fused CE，但套件安裝成功不代表 GPU kernel 已通過驗證。若 fused 是必要後端，請用 `./kai doctor --check-ce --loss-backend fused`，讓核心失敗時直接中止檢查。之後用 `./kai plan cpt --goal throughput --compare-fused` 實測哪些 CE 後端在規劃的 GPU 配置上最快。
