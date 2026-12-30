# MAGI-2 W4A16

## Overview

Generate video with stereo audio using a W4A16 checkpoint with symmetric
INT4 weights in groups of 128.

## At a glance

| Setting | Value |
|---|---|
| Image | Prebuilt MAGI-2 image |
| Hardware | 8x S5000 |
| Precision | W4A16 |
| Quantization | Symmetric INT4 weights, group size 128 |
| Tensor parallelism | TP1 |
| Sequence parallelism | Ulysses degree 8 |
| Offload | Distributed layerwise offload (DLO) |
| Denoising steps | 16 |
| Resolution | 1280x720 at 25 fps |
| Endpoint | `POST /v1/videos` |

## Validation

| Item | Value |
|---|---|
| Hardware | 8x S5000 (80 GiB each), TP1, Ulysses degree 8 |
| Prebuilt image | W4A16 checkpoint, [10-second D05 request](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#text-variations), 250 frames with stereo audio |

## Launching the server

Start `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:magi-2` with
all eight GPUs, host networking and host IPC. Mount the assembled W4A16
checkpoint at `/models/MAGI-2`.

```bash
export VLLM_DLO_ASYNC_PREFETCH=1
export MAGI2_MUSA_QKV=1 MAGI2_MUSA_ROUTE=1 MAGI2_MUSA_GROUPED_MOE=1
export MAGI2_MUSA_W8A8_ATTN=0 MAGI2_MUSA_MOE_FUSED=0
export MAGI2_MUSA_SAGE=0 MAGI2_MUSA_SAGE_SINGLE_QUANT=0

VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

## Generating a video

In a second terminal, use the [four-second request and download steps](magi-2.md#generating-a-video)
from the BF16 recipe. The request format is the same for all three precisions.

## Configuration notes

Use a [prequantized W4A16 checkpoint](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md#w4a16-checkpoints)
and leave online quantization and the BF16 host cache off. The loader detects
packed INT4 weights in `base/` and unpacks them into BF16 on the host.
Allow enough host memory for the unpacked weights.
