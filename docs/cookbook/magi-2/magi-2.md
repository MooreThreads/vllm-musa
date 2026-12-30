# MAGI-2 BF16

## Overview

Generate video with stereo audio from a text prompt using the BF16
[`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) checkpoint.

## At a glance

| Setting | Value |
|---|---|
| Image | vLLM-Omni on vLLM-MUSA |
| Hardware | 8x S5000 |
| Precision | BF16 |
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
| Source install | BF16 development weights, pinned host cache off, 4-second request, 102 frames with stereo audio |
| Prebuilt image | BF16 development weights, [10-second D05 request](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#text-variations), 250 frames with stereo audio |

## Launching the server

For quantized checkpoints, see [FP8](magi-2-fp8.md) or
[W4A16](magi-2-w4a16.md).

For the [prebuilt image](#prebuilt-image), set the environment variables and
change the pipeline class as described there before starting the server.

For a source build, check `vllm.__version__` in the prebuilt MAGI-2 image.
Choose the vLLM-MUSA branch whose `VLLM_TAG` in `third_party/PINS` matches
that release. Pass the matching base image to `docker/build_omni_image.sh`
with `--base`. Use `--target test` for an editable vLLM-Omni install so the
MUSA routing kernel can find `tl_atomic_helper.h`.

Start the container with all eight GPUs, host networking and host IPC.
Mount the [assembled checkpoint](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
at `/models/MAGI-2`.

The BF16 command uses `torch-musa` and Triton with distributed layerwise offload.

```bash
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

## Generating a video

In a second terminal on the same host, submit a four-second text-to-video request.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -o t2va.job.json
```

Use the `id` from `t2va.job.json` to [poll the job and download `output.mp4`](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#poll-and-download),
then [check the video and audio streams](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#check-the-output).
Expect 102 frames at 25 fps and 44.1 kHz stereo audio.

## Configuration notes

### BF16 host cache

The launch command leaves the pinned host cache off. For ten-second BF16
generation, the [upstream S5000 example](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md#start-a-server)
uses 72 GiB of pinned host memory per worker.

### Prebuilt image

With `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:magi-2`,
replace `Magi2VideoPipeline` with `Magi2BasePipeline` in the launch command.
Before starting the server, set these variables in the same shell.

```bash
export VLLM_DLO_ASYNC_PREFETCH=1
export MAGI2_MUSA_QKV=1 MAGI2_MUSA_ROUTE=1 MAGI2_MUSA_GROUPED_MOE=1
export MAGI2_MUSA_W8A8_ATTN=0 MAGI2_MUSA_MOE_FUSED=0
export MAGI2_MUSA_SAGE=0 MAGI2_MUSA_SAGE_SINGLE_QUANT=0
```
