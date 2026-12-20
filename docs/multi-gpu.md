# Single-GPU, layer-split and DDP training

[Home](../README.md) · **English** · [繁體中文](multi-gpu.zh-TW.md)

Lai uses the first visible GPU by default. It does not split the model or turn on DDP merely because more GPUs are visible. Choose the devices with `CUDA_VISIBLE_DEVICES`, then choose a training mode:

| Situation | Mode |
|---|---|
| The model fits on one GPU | Use the default single-GPU mode without a multi-GPU flag. |
| The model only fits across two GPUs | `--split-model` splits the layers of one full model across the first two visible GPUs, reducing memory required per GPU. |
| A full replica fits on each GPU and you want higher throughput | `--nproc N` starts DDP. Each GPU keeps a separate full replica and processes a different part of the data before gradients are synchronized. DDP does not pool GPU memory. |

```bash
# Split one full model across two GPUs
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --split-model

# Use two replicas for higher throughput
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --nproc 2 --gradient-accumulation 8
```

- Layer splitting and DDP are mutually exclusive. Layer splitting supports full-weight CPT, SFT, RL and QAT. DDP supports CPT, SFT and QAT, but not RL or the experimental MoE path. LoopRes supports CUDA layer-split CPT/SFT with all 12 recurrent layers kept on the same GPU; only the boundaries outside the loop can cross GPUs. With your own launcher, use `torchrun --standalone --nproc-per-node=2 ./lai train cpt --model Qwen/Qwen3.5-2B --ddp …` without `--nproc`. For `torchrun`, pass an exact commit SHA if specifying `--revision`; `--nproc` can resolve a shared tag or branch before the workers launch.
- The DDP batch per update is GPUs × per-GPU batch × accumulation steps. The example uses two GPUs with eight accumulation steps each to match one GPU with 16.
- In `run.json`, layer splitting records `signature.placement=cuda-two-gpu-layer-split-v1`. DDP records `hardware.backend=nccl` and `signature.world_size`; `metrics.jsonl` also reports per-GPU peaks. Only rank 0 saves checkpoints. For an exact resume, keep the same mode and number of GPUs.
