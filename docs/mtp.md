# Multi-token prediction (MTP)

[Home](../README.md) · **English** · [繁體中文](mtp.zh-TW.md) · [Training stages](training-stages.md)

The default remains text-only next-token training. Enable the pretrained auxiliary predictor explicitly on a full-parameter CPT, SFT, or QAT run:

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-mtp --mtp --mtp-weight 0.3
./lai train sft --data data/sft --output runs/sft-mtp --init-full runs/cpt-mtp --mtp
./lai smoke --mtp --output runs/mtp-smoke
```

`--mtp` and `--no-mtp` are the two settings of the same switch. Omitting both leaves it off. `--no-mtp` makes that choice explicit in a script or experiment configuration. A new stage can choose differently; exact checkpoint resume requires the same setting and, when enabled, the same `--mtp-weight`. With MTP enabled the checkpoint contains the trained branch. A new enabled stage whose parent omitted MTP initializes the branch from the **official pretrained weights**, not random parameters. When disabled, only the main text weights are loaded and trained.

The pinned 2B checkpoint has 15 BF16 `mtp.*` tensors (60,828,160 parameters, excluding the shared embeddings and output head). Their names and shapes were checked against the published safetensors header. The implementation loads these official auxiliary weights, shares the original token embedding and LM head, and uses the one additional full-attention layer. For the token at t, MTP combines the trunk hidden state at t and the teacher-forced embedding at t+1 to predict t+2. It uses causal attention at shifted positions. CPT and answer-only SFT use the existing target mask; the first supervised target is excluded from the auxiliary loss, and neither prompt/history nor padding contributes. The joint training objective is

`(sum(NTP cross-entropy) + mtp_weight × sum(MTP cross-entropy)) / NTP supervised tokens`.

The denominator is identical across microbatches and DDP ranks; the reported training loss includes the auxiliary loss; validation loss remains ordinary next-token cross-entropy for direct comparison. The coefficient 0.3 is a configurable starting point, not a claimed optimal or official Qwen value.

CPU/CUDA full-parameter CPT/SFT/QAT are supported. MTP is not implemented for adapter-only optimization, TPU, or RL policy updates. In QAT the auxiliary branch is not fake-quantized since ordinary GGUF export omits it. Evaluation and GGUF CPU export use only the updated text trunk: training MTP does not automatically enable speculative decoding. Training with MTP requires extra compute and memory.

References: [Qwen3.5-2B config and weight index](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc), [vLLM Qwen3.5 predictor structure](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py), [DeepSeek-V3 multi-token prediction objective](https://arxiv.org/abs/2412.19437).
