# Qwen-Image-2.1 BF16

## Overview

Text-to-image and image-editing recipe for the base Qwen-Image-2.1 checkpoint at
its native BF16 precision. A single `vllm serve` instance answers both
`POST /v1/images/generations` and `POST /v1/images/edits` (up to 10 reference
images), and serves as the reference configuration for the other three recipes
in this section.

> [!TIP]
> Use this profile for native BF16 DiT fidelity across both text-to-image and
> image editing. The launch command enables `--vae-fast-path channels_last` for
> faster VAE decoding while leaving `--vae-encode-fast-path` at its bit-exact
> `lossless` default for reference-image encoding; omit
> `--vae-fast-path channels_last` when bitwise VAE decode parity is also
> required. The FP8 recipe in this section trades a visible DiT fidelity cost
> for lower latency.

## At a glance

| Setting | Value |
|---|---|
| Image | vLLM-Omni image built by `docker/build_omni_image.sh` |
| Hardware | 1x S5000 |
| Precision | BF16 |
| Tensor parallelism | TP1 |
| Denoising steps | 20 (recipe value, not a checkpoint default) |
| Resolution | 1024x1024 (or `auto` from input on image edits) |
| Guidance | `true_cfg_scale` 1.0 |
| VAE fast path | `channels_last` decode, `lossless` encode (default) |
| Endpoints | `POST /v1/images/generations`, `POST /v1/images/edits` |

## Validation

| Item | Value |
|---|---|
| Checkpoint | [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) (BF16) |
| Hardware | 1x S5000, TP1 |
| Served request | 1024x1024, batch 1, seed 42, `true_cfg_scale` 1.0, 20 steps |

## Launching the server

One server handles both text-to-image and image-editing traffic. Add
`--max-num-seqs 1` (and `--vae-use-tiling` if needed) when serving requests with
many high-resolution reference images on a single card; see
[Configuration notes](#configuration-notes) for VAE fast-path and image-editing
options.

```bash
export TORCHINDUCTOR_COMPILE_THREADS=1
export MUSA_VISIBLE_DEVICES=0

vllm serve /models/Qwen-Image-2.1 --omni \
  --host 0.0.0.0 \
  --vae-fast-path channels_last \
  --port 8000
```

## Generating an image

```bash
curl -s -X POST http://localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "a photorealistic latte in a white ceramic cup on a wooden table, morning light",
    "size": "1024x1024",
    "seed": 42,
    "true_cfg_scale": 1.0,
    "num_inference_steps": 20
  }' | python3 -c 'import base64,json,sys; open("latte.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

## Editing an image

Send one or more local reference images (up to 10, preserving RGBA transparency
when present) as `multipart/form-data` to `POST /v1/images/edits` against the
same running server:

```bash
curl -s -X POST http://localhost:8000/v1/images/edits \
  -F 'image=@latte.png' \
  -F 'prompt=place a warm croissant on a small plate beside the cup and add soft rain on a window behind it' \
  -F 'size=1024x1024' \
  -F 'seed=42' \
  -F 'true_cfg_scale=1.0' \
  -F 'num_inference_steps=20' \
  | python3 -c 'import base64,json,sys; open("latte_edit.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

For multi-image composition or style/subject transfer, repeat `-F image=@...`
(or pass `-F 'url=https://...'`). You can also call `POST /v1/chat/completions`
with `image_url` content parts and generation controls under `extra_body` (pipe
the JSON body through `curl -d @-` so a multi-megabyte base64 PNG never hits
shell `ARG_MAX`):

```bash
python3 -c '
import base64, json
b64 = base64.b64encode(open("latte.png", "rb").read()).decode()
print(json.dumps({
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "convert this photo into a studio watercolor illustration"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
    "extra_body": {
        "size": "1024x1024",
        "seed": 42,
        "true_cfg_scale": 1.0,
        "num_inference_steps": 20,
    },
}))
' | curl -s -X POST http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @- \
  | python3 -c 'import base64,json,sys; url=json.load(sys.stdin)["choices"][0]["message"]["content"][0]["image_url"]["url"]; open("latte_chat_edit.png","wb").write(base64.b64decode(url.split(",",1)[1]))'
```

## Configuration notes

- **VAE decoder fast path (`--vae-fast-path`)**: `--vae-fast-path channels_last`
  converts the 49 decoder convolution weights to NHWC and runs the single-pass
  fused Triton RMSNorm+SiLU, upsample, and residual kernels across all 36
  decoder norms (~42% faster `1024x1024` decode and ~44% lower peak decode
  memory on S5000, RGB PSNR typically 57–60 dB against `off`). Omit the flag to
  keep vLLM-Omni's default `lossless` fast path (bitwise identical to `off`,
  ~18–19% faster decode), or pass `--vae-fast-path off` for the unpatched
  reference decoder.
- **VAE encoder fast path (`--vae-encode-fast-path`, image editing)**: leave
  `--vae-encode-fast-path` at its default `lossless`. On S5000, `lossless`
  reference-image encoding is both ~12% faster and **bitwise identical** to
  `--vae-encode-fast-path off`, whereas `--vae-encode-fast-path channels_last`
  adds layout-conversion overhead on the smaller encoder shapes while giving up
  bit-exactness.
- **Image-edit sizing, memory, and batching**: each request accepts up to 10
  condition images (`-F image=@ref1.png -F image=@ref2.png ...`). Every
  additional condition image adds a VAE encode pass and extends the `Qwen3-VL` +
  latent prefix KV cache across denoising steps: keep `--max-num-seqs 1` on a
  single S5000 for multi-image edits, add `--vae-use-tiling` (and
  `--vae-use-slicing`) when high-resolution or many-reference edits approach
  memory limits, or add `--step-execution` (with `--max-num-seqs <N>`) for
  per-step cancellation and batching across requests with matching
  condition-image layouts. On `POST /v1/images/edits`, omitting `size` defaults
  to `auto` (the first input image's dimensions, rounded to multiples of 32);
  pass `size=1024x1024` (or another multiple of 32) to fix the output canvas.
- **Guidance (`true_cfg_scale`)**: `Qwen-Image-2.1` uses `true_cfg_scale` (not
  `guidance_scale`). `1.0` disables classifier-free guidance and runs a single
  branch per step; setting `true_cfg_scale > 1.0` with `negative_prompt` enables
  negative-prompt CFG at roughly 2x transformer cost per step.
- `TORCHINDUCTOR_COMPILE_THREADS=1` is required, not a tuning choice. Inductor's
  parallel compile workers fork, and the MUSA runtime cannot be re-initialised in
  a forked subprocess, so the first cold compile dies before any image is
  produced. `VLLM_WORKER_MULTIPROC_METHOD=spawn` does not cover it: the fork is
  inside Inductor's own pool. Serialising compilation changes compile wall time
  only, not the generated code.
- Set `MUSA_VISIBLE_DEVICES` to a concrete index. The literal `all` is rejected
  downstream where the value is parsed as an integer.
- 20 steps is this recipe's choice. The checkpoint's scheduler declares no step
  count, so the number is yours to pick; latency is close to linear in it.
- `enable_cuda_graph_decode` defaults to on and has **no effect on this
  platform**: the capture path is gated to CUDA devices, so the flag is inert.
  Leaving it at the default is correct — forcing the capture path on is slower per
  image, because graph replay costs more per step than eager execution here and
  each request pays a capture.
- The first start compiles the pipeline, so the server does not accept requests
  immediately; a cold Inductor cache makes it longer. The first request after
  that is slower than the steady state.
- The checkpoint is released under the Qwen Research License. Read it before
  deploying; it is not one of the permissive licences.

Return to the [Qwen-Image recipe index](README.md).
