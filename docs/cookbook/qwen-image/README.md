# Qwen-Image Cookbook

Text-to-image recipes. These serve a **diffusion** pipeline through vLLM-Omni, so
they differ from the rest of the cookbook in three ways: the server needs the
`--omni` flag, requests go to `/v1/images/generations` instead of
`/v1/chat/completions`, and the image is the Omni image built by
`docker/build_omni_image.sh` rather than a `vllm-openai` release tag.

Back to the [full serving cookbook](../README.md).

| Model | Precision | Steps | Hardware | Recipe |
|---|---|---|---|---|
| Qwen-Image-2.1 | BF16 | 20 | 1x S5000, TP1 | [Open recipe](qwen-image-2.1-bf16.md) |
| Qwen-Image-2.1 | FP8 | 20 | 1x S5000, TP1 | [Open recipe](qwen-image-2.1-fp8.md) |
| Qwen-Image-2.1-Turbo | BF16 | 8 | 1x S5000, TP1 | [Open recipe](qwen-image-2.1-turbo-bf16.md) |
| Qwen-Image-2.1-Turbo | FP8 | 8 | 1x S5000, TP1 | [Open recipe](qwen-image-2.1-turbo-fp8.md) |

## Choosing a recipe

- **BF16** is the reference precision for the DiT. To keep VAE decoding bitwise
  identical to `--vae-fast-path off`, omit `--vae-fast-path channels_last` so the
  default `lossless` fast path runs instead.
- **FP8** quantizes the DiT's linears at load time from the same BF16 checkpoint
  and serves it faster. It changes the image, sometimes visibly. Use it for
  throughput, not when a pinned prompt and seed must keep reproducing a known
  image.
- **Turbo** is a different, distilled checkpoint that carries its own 8-step
  schedule. It is the largest win available here and its output is its own, not
  an approximation of the base model's.
- The two stack: Turbo plus FP8 is the fastest of the four.

Latency depends on resolution, step count, guidance and host; measure your own
prompt set and request shape before committing to a profile.

Both checkpoints are released under the Qwen Research License. Read it before
deploying either one; neither is under a permissive licence.

## Building the Omni image

All four performance recipes select `--vae-fast-path channels_last`. On MUSA,
the Wan-family VAE fast path requires an Omni revision containing
[vLLM-Omni PR #11708](https://github.com/vllm-project/vllm-omni/pull/11708), and
also picks up the wider 2048-channel fused RMSNorm+SiLU path from
[vLLM-Omni PR #11513](https://github.com/vllm-project/vllm-omni/pull/11513).
The validation tables record the previous Omni pin, `31c8986250d`, which
predates MUSA Wan VAE fast-path enablement. The new pin and four-mode
measurements are pending once both PRs merge.

Set `QWEN_IMAGE_OMNI_REF` to the full commit SHA containing the changes and
`VLLM_MUSA_IMAGE` to the pinned vLLM-MUSA v0.32 base image. Build one image
for all four recipes:

```bash
: "${VLLM_MUSA_IMAGE:?Set VLLM_MUSA_IMAGE to the pinned vLLM-MUSA base image}"
: "${QWEN_IMAGE_OMNI_REF:?Set QWEN_IMAGE_OMNI_REF to the pinned Omni revision}"
bash docker/build_omni_image.sh --omni-ref "$QWEN_IMAGE_OMNI_REF" \
  --tag "vllm-omni-musa:$QWEN_IMAGE_OMNI_REF"
```

See [Omni compatibility](../../omni_compat.md) for the vLLM compatibility shim.

## VAE fast-path options

With [vLLM-Omni PR #11708](https://github.com/vllm-project/vllm-omni/pull/11708),
vLLM-Omni installs the eager Wan-family VAE fast path on MUSA at model load,
matching CUDA and XPU without per-shape `torch.compile` warmup:

- `--vae-fast-path channels_last` (used by the four recipes below) converts the
  49 decoder convolution weights to NHWC and runs the single-pass fused Triton
  RMSNorm+SiLU, upsample, and residual kernels. Including
  [vLLM-Omni PR #11513](https://github.com/vllm-project/vllm-omni/pull/11513)
  widens the channels-last norm kernel cap to 2048 so all 36 `Qwen-Image-2.1`
  decoder norms (including the 18 `1152`-channel blocks) fuse, cutting
  `1024x1024` decode time by ~42% and peak decode memory from ~5.1 GiB to
  ~2.9 GiB (RGB PSNR typically 57–60 dB against `off`).
- `--vae-fast-path lossless` (vLLM-Omni's default when `--vae-fast-path` is
  omitted) is bitwise identical to `--vae-fast-path off` while still cutting
  `1024x1024` decode time by ~18–19%.
- `--vae-fast-path off` runs the reference decoder forwards, e.g. for bisecting
  numerical differences.

After the server is ready, run the selected recipe's **Generating an image**
command once before measuring steady-state latency so the DiT's regional
`torch.compile` blocks finish warming up. Match the measured request's shape and
settings (CFG 1.0, 20 steps for the base checkpoint, and Turbo's bundled
eight-step schedule), check the startup log for
`VAE decoder fast path wan_family (channels_last) active on vae`, and decode the
returned PNG to confirm its dimensions and prompt content.

## Verify a server

```bash
curl -s -X POST http://localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red bicycle leaning on a brick wall","size":"1024x1024","seed":42}' \
  | python3 -c 'import base64,json,sys; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

A pass is a decoded PNG of the requested size whose content matches the prompt.
A `200` alone is not a pass.
