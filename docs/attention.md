# CUDA training acceleration · CUDA 訓練加速

Kai 的 Qwen3.5-2B 包含 **6 層完整注意力**和 **18 層 Gated DeltaNet**。兩種層用不同的加速方式。[固定模型設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## 完整注意力：CUDA 預設用 PyTorch SDPA

不加參數（`--attention-backend auto`）時，CUDA 訓練走 SDPA，不需要另裝 `flash-attn`。PyTorch 依 GPU、精度、張量形狀和遮罩選擇適用的核心，可能用 FlashAttention，也可能用其他核心；Kai 不強制 Flash。訓練原有的 causal mask 和 padding 設定不變。`--attention-backend eager` 可切回參考實作，`run.json` 記錄實際設定。[PyTorch SDPA 說明](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

<a id="delta-net"></a>
## Gated DeltaNet：選用本機 FLA 與 causal-conv1d

這條路徑加速的是**線性注意力與因果卷積**，不是上面的 SDPA。沒有另外安裝時，可照常訓練。要啟用，先在支援的 CUDA 環境中保留 Kai 的 PyTorch 版本，再安裝相容的 kernel。使用與 PyTorch、CUDA 和 Python 相符的 causal-conv1d wheel；若上游未提供，從原始碼編譯需要相符的 CUDA toolkit（含 `nvcc`）。

```bash
uv pip install --torch-backend=auto -r requirements.txt 'flash-linear-attention[cuda]==0.6.2'
uv pip install setuptools wheel packaging ninja
uv pip install --no-build-isolation 'causal-conv1d==1.7.0'
./kai doctor --require-gdn-kernels
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-gdn --require-gdn-kernels
```

在適用的裝置上，Transformers 會使用相容的本機套件，不需要從 Hub 下載可執行核心。`--require-gdn-kernels` 會在訓練前實際跑一段小型前向與反向檢查；如果套件缺失或核心不能運作，直接報錯。DDP 各 rank 檢查自己的 GPU；`--split-model` 檢查兩張卡。`run.json` 會記錄 CUDA 環境中的相關套件版本。完整注意力與 GDN 核心都要保持原設定和相同套件版本才適合精確續跑。

[FLA 安裝說明](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d 專案與 wheel](https://github.com/Dao-AILab/causal-conv1d) · [Transformers 的本機核心選擇](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

## 看加速有沒有用

用相同資料切分、段長、每次更新的批次和模型設定，排除模型載入與第一次核心編譯後，再看 `metrics.jsonl` 中的 `supervised_tokens_per_second` 和 `peak_allocated_per_gpu`。不要把初始化、存檔或網路上傳時間算成 kernel 吞吐，也不必假設切換後一定使用同一種 fused kernel。

**English:** CUDA uses PyTorch SDPA for full attention by default. The optional FLA and causal-conv1d packages accelerate a different part of the model: Gated DeltaNet. Use `./kai doctor --require-gdn-kernels` to check their backward passes, then use the same flag when training to refuse missing or broken kernels. `--attention-backend eager` selects the reference full-attention path.
