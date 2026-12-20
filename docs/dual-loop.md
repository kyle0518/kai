# DualLoop: training, decoding and speed measurements

[README](../README.md) · [繁體中文](dual-loop.zh-TW.md)

DualLoop keeps all 24 pretrained Qwen3.5-2B text layers. It runs L0–L7, L8–L11 twice, gate A, L12–L15 twice, gate B, then L16–L23 (zero-based). Each four-layer group has three Gated DeltaNet layers and one full-attention layer. L15 is visited exactly twice.

The ordinary layer residuals are retained. A gate writes back the difference between the first and second visits: x + tanh(a+b⊙RMSNorm(y−x))⊙(y−x). Its two channel-wise vectors start at zero. There are two independent gates and no new attention over depth. Both visits still run at initialization and in inference; the gate does not skip compute. The gates add 8,192 parameters on the 2B backbone. Appended decode slots 24–27 and 28–31 hold separate second-visit histories: six extra DeltaNet state slots and two extra full-attention KV slots, not extra weight copies.

    ./lai doctor --architecture dualloop
    ./lai plan cpt --architecture dualloop
    ./lai train cpt --model Qwen/Qwen3.5-2B --architecture dualloop \
      --data data/cpt --output runs/dual-cpt
    ./lai train sft --init-full runs/dual-cpt --data data/sft --output runs/dual-sft
    ./lai eval --full-run runs/dual-sft --output runs/dual-eval

Checkpoints retain their architecture. For local --resume keep --architecture dualloop and the original flags, sources and data; no optimizer conversion. An explicit Dense CPT → DualLoop SFT initialization copies the text backbone and starts fresh gates and optimizer; it is not resume. There is no silent conversion of previous LoopRes weights. Full CPT/SFT, DDP, FSDP2, split MP and cached unquantized generation are supported. Stock GGUF export, QAT, RL and TPU are not supported for this architecture.

    ./lai bench-forward --architecture dualloop --device cuda
    ./lai bench-generate --architecture dualloop --device cuda
    ./lai bench-train --device cuda --architecture dualloop --baseline-architecture dense \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-speed.json
    CUDA_VISIBLE_DEVICES=0,1 ./lai bench-train --device cuda \
      --architecture dualloop --baseline-architecture dualloop \
      --baseline-parallelism mp --parallelism mp-pipeline \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-mp-speed.json

For training, the two configurations use matched synthetic batches, separate starts from the same backbone, warm-up and actual optimizer updates. Compare effective tokens/s, step time and per-device peak bytes. For generation, the paired benchmark fixes prompt and output lengths and separates first-token time from decoding. These are not quality measurements or a substitute for a run at the user's real batch and hardware settings.

The DualLoop MP pipeline schedules prefix, suffix and the shared GPU0 head separately, with a two-microbatch decoder window. Either core and its gate stay on one GPU. Keep the architecture fixed on both sides to isolate pipeline performance. No speedup is assumed: device balance, interconnect and local kernels matter. Thirty-two layer executions (+33.3% versus Dense) is a schedule count, not a VRAM or runtime percentage. Tiny CPU tests cannot establish target GPU speed.
