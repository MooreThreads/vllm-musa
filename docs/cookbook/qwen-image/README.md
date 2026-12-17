# Qwen-Image Cookbook

Text-to-image and image-editing recipes. `Qwen-Image-2.1` and
`Qwen-Image-2.1-Turbo` share a unified `QwenImage21Pipeline` served through
vLLM-Omni, so a single `vllm serve ... --omni` instance handles both pure
text-to-image (`POST /v1/images/generations`) and image-conditioned editing
(`POST /v1/images/edits` or multimodal `POST /v1/chat/completions`, with 1–10
condition images per request). They differ from the autoregressive recipes in
three ways: the server needs `--omni`, image requests use the OpenAI Images
endpoints (or `image_url` parts on `/v1/chat/completions`), and the container is
the Omni image built by `docker/build_omni_image.sh` rather than a
`vllm-openai` release tag.

Back to the [full serving cookbook](../README.md).

| Model | Precision | Steps | Hardware | Tasks | Recipe |
|---|---|---|---|---|---|
| Qwen-Image-2.1 | BF16 | 20 | 1x S5000, TP1 | Text-to-image, image edit | [Open recipe](qwen-image-2.1-bf16.md) |
| Qwen-Image-2.1 | FP8 | 20 | 1x S5000, TP1 | Text-to-image, image edit | [Open recipe](qwen-image-2.1-fp8.md) |
| Qwen-Image-2.1-Turbo | BF16 | 8 | 1x S5000, TP1 | Text-to-image, image edit | [Open recipe](qwen-image-2.1-turbo-bf16.md) |
| Qwen-Image-2.1-Turbo | FP8 | 8 | 1x S5000, TP1 | Text-to-image, image edit | [Open recipe](qwen-image-2.1-turbo-fp8.md) |

## Choosing a recipe

- **BF16** is the reference precision for the DiT. All four recipes serve with
  `--vae-fast-path channels_last` and keep `--vae-encode-fast-path` at its
  default `lossless`; omit `--vae-fast-path channels_last` when VAE decoding
  must stay bitwise identical to `--vae-fast-path off` (the default `lossless`
  decoder fast path runs instead).
- **FP8** quantizes the DiT's linears at load time from the same BF16 checkpoint
  while keeping the `Qwen3-VL` vision-language encoder and RGBA VAE in BF16. It
  serves both text-to-image and image editing faster, and it changes the image,
  sometimes visibly. Use it for throughput, not when a pinned prompt and seed
  must keep reproducing a known image.
- **Turbo** is a different, distilled checkpoint that carries its own 8-step
  schedule for both text-to-image and image editing. It is the largest win
  available here and its output is its own, not an approximation of the base
  model's.
- The two stack: Turbo plus FP8 is the fastest of the four.

Latency depends on resolution, condition-image count, step count, guidance and
host; measure your own prompt set and request shape before committing to a
profile.

Both checkpoints are released under the Qwen Research License. Read it before
deploying either one; neither is under a permissive licence.

## Building the Omni image

All four recipes run in the same image. Build it once from a vLLM-MUSA base
image:

```bash
export VLLM_MUSA_IMAGE=<your vLLM-MUSA base image>
bash docker/build_omni_image.sh
```

`docker/build_omni_image.sh` builds against upstream vLLM-Omni `origin/main` by
default and tags the image `vllm-omni-musa:origin-main` (`--tag` overrides the
output tag, and `--omni-ref <ref>` selects a specific branch or tag). See
[Omni compatibility](../../omni_compat.md) for the shim that absorbs upstream
vLLM-Omni drift and how to verify it.

## VAE fast-path options

vLLM-Omni installs the eager Wan-family VAE fast paths on MUSA at model load,
matching CUDA and XPU without per-shape `torch.compile` warmup. Text-to-image
runs only the VAE decoder, whereas image editing also runs the VAE encoder on
each condition image:

- **Decoder (`--vae-fast-path`)**:
  - `--vae-fast-path channels_last` (used by all four recipes below) converts the
    49 decoder convolution weights to NHWC and runs the single-pass fused Triton
    RMSNorm+SiLU, upsample, and residual kernels across all 36 `Qwen-Image-2.1`
    decoder norms, cutting `1024x1024` decode latency by ~42% and peak decode
    memory from ~5.1 GiB to ~2.9 GiB (RGB PSNR typically 57–60 dB against `off`).
  - `--vae-fast-path lossless` (vLLM-Omni's default when `--vae-fast-path` is
    omitted) is bitwise identical to `--vae-fast-path off` while still cutting
    `1024x1024` decode latency by ~18–19%.
  - `--vae-fast-path off` runs the reference decoder forwards, e.g. for bisecting
    numerical differences.
- **Encoder (`--vae-encode-fast-path`, image editing)**:
  - `--vae-encode-fast-path lossless` (vLLM-Omni's default — leave the flag
    unset) is both faster (~12% lower `1024x1024` encode latency and lower peak
    memory) and **bitwise identical** to `--vae-encode-fast-path off` on S5000.
    Do not pass `--vae-encode-fast-path channels_last`: NHWC layout conversion
    adds overhead on the smaller encoder activation shapes while giving up
    bit-exactness.
  - `--vae-encode-fast-path off` runs the unpatched reference encoder.

After the server is ready, send one warmup request before measuring steady-state
latency so the DiT's regional `torch.compile` blocks finish warming up, check
the startup log for
`VAE decoder fast path wan_family (channels_last) active on vae` and
`VAE encoder fast path wan_family (lossless) active on vae`, and decode the
returned PNG to confirm its dimensions and prompt content.

## Image editing options

One `vllm serve` deployment serves text-to-image and image editing concurrently.
For workloads dominated by multi-reference or high-resolution image edits:

- **Condition-image count and memory**: each request accepts up to 10 condition
  images (`-F image=@ref1.png -F image=@ref2.png ...`). Every additional
  condition image adds a VAE encode pass and extends the `Qwen3-VL` + latent
  prefix KV cache across denoising steps. Keep `--max-num-seqs 1` on a single
  S5000 when serving multi-image edits, and add `--vae-use-tiling` (and
  `--vae-use-slicing`) to `vllm serve` if high-resolution or many-reference
  requests approach memory limits.
- **Step-wise scheduling**: add `--step-execution` (with `--max-num-seqs <N>`)
  when you want per-step request cancellation or want compatible requests with
  matching condition-image layouts to batch across denoising steps.
- **Output dimensions**: `POST /v1/images/edits` defaults `size` to `auto`
  (preserving the first input image's dimensions, rounded to multiples of 32);
  pass `-F size=1024x1024` (or another multiple of 32) to fix the output canvas.
  On `POST /v1/chat/completions`, omitting `size` / `width` / `height` derives a
  ~`1024x1024`-area canvas matching the last condition image's aspect ratio.
- **Endpoints**: use `POST /v1/images/edits` (`multipart/form-data`) for direct
  file uploads, or `POST /v1/chat/completions` (`application/json` with
  `image_url` data URIs and parameters under `extra_body`) when routing through
  an OpenAI Chat client.
- **Dedicated `Qwen-Image-Edit` checkpoints**: `Qwen/Qwen-Image-Edit` and
  `Qwen/Qwen-Image-Edit-2509` use the same Wan-family VAE fast path and accept
  the same `vllm serve <model> --omni --vae-fast-path channels_last` launch
  flags (`guidance_scale` replaces `true_cfg_scale` on those older pipelines).

## Verify a server

Text-to-image (`POST /v1/images/generations`):

```bash
curl -s -X POST http://localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red bicycle leaning on a brick wall","size":"1024x1024","seed":42}' \
  | python3 -c 'import base64,json,sys; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

Image editing (`POST /v1/images/edits`, reusing `out.png` or any local image):

```bash
curl -s -X POST http://localhost:8000/v1/images/edits \
  -F 'image=@out.png' \
  -F 'prompt=turn the brick wall into a snowy winter street at dusk, keep the red bicycle' \
  -F 'size=1024x1024' \
  -F 'seed=42' \
  | python3 -c 'import base64,json,sys; open("edited.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

A pass is a decoded PNG of the requested size whose content matches the prompt
(and preserves the reference subject on edit requests). A `200` alone is not a
pass.
