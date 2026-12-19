# Linux GPU 訓練環境

[首頁](../README.zh-TW.md) · [English](environment.md) · **繁體中文**

先安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)，確認主機的 NVIDIA 驅動程式能透過 `nvidia-smi` 看見 GPU。標準流程不必先安裝 Python、PyTorch 或 Docker。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
```

GPU 訓練的完整注意力使用 PyTorch 內建的 SDPA。若要安裝選用的 Gated DeltaNet 核心，或用 `doctor` 檢查它們，請看 [CUDA 訓練加速](attention.zh-TW.md)。

根目錄的 `requirements.txt` 固定 PyTorch 版本，並納入 `training/requirements-sft.txt` 中固定版本的訓練套件。這份 checkout 本身就是命令列工具，不需要額外安裝成可編輯的 Python 套件。開新終端時，請先重新啟用 `.venv`，再執行 `./kai`。

`auto` 會依驅動程式選擇 PyTorch 後端。若偵測不到 GPU，可能裝到僅支援 CPU 的版本；Kai 的 `doctor` 不會在未告知的情況下改用 CPU 訓練。若偵測到的後端沒有對應這個 PyTorch 版本的套件，請重建環境。**只有驅動程式支援 CUDA 13.0 時**，才可執行 `uv pip install --reinstall-package torch --torch-backend=cu130 -r requirements.txt`。參考 [uv 的 PyTorch 指南](https://docs.astral.sh/uv/guides/integration/pytorch/)及 [PyTorch 2.12.0 的官方套件對照表](https://pytorch.org/get-started/previous-versions/#v2120)。

**已有可用的 CUDA 版 PyTorch？** 在該環境執行 `./kai setup`，它會用當前環境的 Python／pip 安裝訓練套件，不替換現有的 torch。這是給已裝好 pip 的環境使用的替代方式，不是跑過 `uv pip install` 後的額外步驟。

**只跑 CPU 測試：**用 `uv pip install --torch-backend=cpu -r requirements.txt`。CPU 測試通過不等於已驗證 GPU 訓練。
