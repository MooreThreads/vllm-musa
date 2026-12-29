# MAGI-2 on MTT S5000

## Overview

Generate a video with stereo audio from a text prompt on eight MTT S5000 GPUs.
Use vLLM-Omni with `torch-musa` and Triton.

## At a glance

| Setting | Value |
|---|---|
| Image | vLLM-Omni on vLLM-MUSA |
| Hardware | 8x S5000 (80 GiB each) |
| Precision | BF16, W8A8 FP8, W4A16 (prebuilt image only) |
| Tensor parallelism | TP1 |
| Sequence parallelism | Ulysses degree 8 |
| Offload | Distributed layerwise offload (DLO) |
| Text example | 4 seconds, 1280x720, 25 fps, 16 steps |
| Endpoint | `POST /v1/videos` |

## Launching the server

Use a vLLM-MUSA base image with vLLM 0.36.0 and an editable vLLM-Omni
install (`--target test` in the [v0.36.0-dev image build guide](https://github.com/MooreThreads/vllm-musa/blob/v0.36.0-dev/docs/omni_compat.md#the-image))
or the [prebuilt image](#prebuilt-image). An editable install keeps
`tl_atomic_helper.h` available for MUSA to compile the routing kernel.

Start the container with all eight GPUs, host networking and host IPC.
Mount the [assembled checkpoint](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
at `/models/MAGI-2`.

### BF16 with distributed layerwise offload

```bash
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

### W8A8 FP8 (block size 128)

Mount the assembled FP8 checkpoint at `/models/MAGI-2`. Keep TP1 and append
this option to the BF16 command.

```text
--diffusion-quantization-config '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}'
```

### Prebuilt image

With `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:magi-2`,
replace `Magi2VideoPipeline` with `Magi2BasePipeline`
in the launch command. Before starting the server, set the variables for your
checkpoint in the same shell.

For BF16 or W4A16 (INT4, group size 128), use the BF16 command with these settings.

```bash
export VLLM_DLO_ASYNC_PREFETCH=1
export MAGI2_MUSA_QKV=1 MAGI2_MUSA_ROUTE=1 MAGI2_MUSA_GROUPED_MOE=1
export MAGI2_MUSA_W8A8_ATTN=0 MAGI2_MUSA_MOE_FUSED=0
export MAGI2_MUSA_SAGE=0 MAGI2_MUSA_SAGE_SINGLE_QUANT=0
```

For W8A8 FP8, include the FP8 option and use these settings.

```bash
export VLLM_DLO_ASYNC_PREFETCH=1
export MAGI2_MUSA_QKV=0 MAGI2_MUSA_ROUTE=0 MAGI2_MUSA_GROUPED_MOE=0
export MAGI2_MUSA_W8A8_ATTN=1 MAGI2_MUSA_MOE_FUSED=1
export MAGI2_MUSA_SAGE=1 MAGI2_MUSA_SAGE_SINGLE_QUANT=1
```

## Generating a video

In a second terminal on the same host, run the [four-second text example](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#text).
Use the `id` from `t2va.job.json` to [poll the job and download `output.mp4`](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#poll-and-download),
then [check the video and audio streams](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#check-the-output).

## Validation

We ran the four-second example on eight S5000 GPUs with `Magi2VideoPipeline`,
BF16 development weights and an editable install of vLLM-Omni
[`e79e9fb4e`](https://github.com/vllm-project/vllm-omni/commit/e79e9fb4e1a8324a539e5209cf14c2aee934e1f0) on vLLM 0.36.0.
With the pinned host cache off, the run produced 102 frames at 25 fps
with 44.1 kHz stereo audio.

The prebuilt image produced video with stereo audio for the [ten-second D05 caption](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#text-variations)
with BF16 development weights, W8A8 FP8 and W4A16 (16 steps, seed 42).

The [upstream S5000 test](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md#validation)
used 72 GiB of pinned host cache per worker for ten-second BF16 generation.
