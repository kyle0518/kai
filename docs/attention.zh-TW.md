# CUDA 訓練加速

[首頁](../README.zh-TW.md) · [English](attention.md) · **繁體中文**

KAI 的 Qwen3.5-2B 包含 **6 層完整注意力**和 **18 層 Gated DeltaNet**。兩種層用不同的加速方式。[固定模型設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## 完整注意力：CUDA 預設用 PyTorch SDPA

不加參數（`--attention-backend auto`）時，CUDA 訓練走 SDPA，不需要另裝 `flash-attn`。PyTorch 依 GPU、精度、張量形狀和遮罩選擇適用的核心，可能用 FlashAttention，也可能用其他核心；KAI 不強制 Flash。訓練原有的 causal mask 和 padding 設定不變。`--attention-backend eager` 可切回參考實作，`run.json` 記錄實際設定。[PyTorch SDPA 說明](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

<a id="delta-net"></a>
## Gated DeltaNet：CUDA 必裝套件

CUDA 安裝流程在 PyTorch 裝好後，會安裝固定版本的 `flash-linear-attention[cuda]`、`causal-conv1d` 和 `liger-kernel`，不會更換已選定的 PyTorch。FLA 與 causal-conv1d 加速的是線性注意力和因果卷積，不是完整注意力的 SDPA。預設安裝的 Liger Kernel 基礎套件提供選用的融合交叉熵、RMSNorm 與 SwiGLU；不會自動啟用。CPU 和 TPU 不安裝這組 CUDA 套件。

```bash
bash training/setup-uv.sh
source .venv/bin/activate
./kai doctor
```

若已有 CUDA PyTorch 環境，改用 `./kai setup`。安裝器會先核對官方發行清單，有相容的 wheel 才下載；若沒有，就直接編譯固定版原始碼。若需從原始碼編譯 `causal-conv1d`，要有與 PyTorch CUDA 版本相容的工具組（含 `nvcc`）和 C++ 編譯器。離線時用 `--wheelhouse` 提供兩個套件及相關依賴，其中 causal-conv1d 的 wheel 要符合 Python、PyTorch、CUDA 和 C++ ABI。

`doctor` 會確認兩個套件能匯入，並在實際使用的 GPU 上測試前向和反向。訓練也會重新檢查；若某張卡未通過，會印原因並使用 PyTorch 參考路徑。裝好不等於這張卡就一定能用快核心。

若這次必須要快路徑，可加 `--require-gdn-kernels`，任何參與的 GPU 未通過都直接報錯。若要做慢路徑對照，或遇到 CUDA 核心讓當前程序無法繼續，用 `--gdn-kernels off` 在新程序停用選用核心，不影響完整注意力的 SDPA。DDP 各 rank 檢查自己的 GPU，並採用共同可用路徑；`--split-model` 檢查兩張卡。`run.json` 記錄每張卡的路徑、理由和套件版本。完整注意力與 GDN 核心都要保持原設定和相同套件版本才適合精確續跑。

### 預先編譯與匯出 causal-conv1d wheel

在有 CUDA PyTorch 和相容編譯工具的 Linux 機器上，啟用與目標訓練機相符的 Python 環境。可以在開訓前先編譯一次：

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

腳本會核對 PyPI 原始碼的 SHA-256，再用目前的 PyTorch 編譯。產出包括真正的 `.whl` 和一份 JSON，記錄 Python、PyTorch、CUDA、C++ ABI 及 wheel 雜湊。不會開始訓練，也不會更換 PyTorch。若已備妥固定版原始碼壓縮檔，可用 `--source-archive PATH`；用 `--jobs N` 可指定編譯並行數。

不同目標環境請分開放。把 wheel 和 JSON 複製到環境相符的 Linux 訓練機，用 `bash training/setup-uv.sh --causal-wheel PATH_TO_WHEEL` 指定 wheel。若已裝好 CUDA PyTorch，可改用 `./kai setup --causal-wheel PATH_TO_WHEEL`。安裝會確認 wheel 與目標環境相容，其他依賴照常安裝；最後跑 `./kai doctor --require-gdn-kernels`。這支腳本只匯出 causal-conv1d；若要完全離線用 `./kai setup --wheelhouse ...`，還要準備 FLA 和其他依賴。

[FLA 安裝說明](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d 專案與 wheel](https://github.com/Dao-AILab/causal-conv1d) · [Transformers 的本機核心選擇](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

## 看加速有沒有用

用相同資料切分、段長、每次更新的批次和模型設定，排除模型載入與第一次核心編譯後，再看 `metrics.jsonl` 中的 `supervised_tokens_per_second` 和 `peak_allocated_per_gpu`。不要把初始化、存檔或網路上傳時間算成 kernel 吞吐，也不必假設切換後一定使用同一種 fused kernel。
