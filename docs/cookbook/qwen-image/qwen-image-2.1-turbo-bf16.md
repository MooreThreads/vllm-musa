# Qwen-Image-2.1-Turbo BF16

## Overview

Qwen-Image-2.1-Turbo is a distilled text-to-image and image-editing checkpoint
that carries its own 8-entry `sample_sigmas` schedule in `model_index.json`. One
`vllm serve` instance answers both `POST /v1/images/generations` and
`POST /v1/images/edits` in 8 denoising steps instead of 20. The saving is the
step count: the per-step cost is unchanged.

> [!TIP]
> Treat Turbo as a different model rather than a faster setting: its output is
> its own, not an approximation of the base model's.

## At a glance

| Setting | Value |
|---|---|
| Image | vLLM-Omni image built by `docker/build_omni_image.sh` |
| Hardware | 1x S5000 |
| Precision | BF16 |
| Tensor parallelism | TP1 |
| Denoising steps | 8, from the checkpoint's own `sample_sigmas` |
| Resolution | 1024x1024 (or `auto` from input on image edits) |
| Guidance | `true_cfg_scale` 1.0 |
| VAE fast path | `channels_last` decode, `lossless` encode (default) |
| Endpoints | `POST /v1/images/generations`, `POST /v1/images/edits` |

## Validation

| Item | Value |
|---|---|
| Checkpoint | [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (BF16, 8-entry `sample_sigmas`) |
| Hardware | 1x S5000, TP1 |
| Served request | 1024x1024, batch 1, seed 42, `true_cfg_scale` 1.0, 8 steps |
| Step source | an explicit `num_inference_steps: 8` and omitting the field produced a byte-identical PNG |

## Launching the server

One server handles both text-to-image and image-editing traffic. Add
`--max-num-seqs 1` (and `--vae-use-tiling` if needed) when serving requests with
many high-resolution reference images on a single card; see
[the BF16 recipe's configuration notes](qwen-image-2.1-bf16.md#configuration-notes).

```bash
export TORCHINDUCTOR_COMPILE_THREADS=1
export MUSA_VISIBLE_DEVICES=0

vllm serve /models/Qwen-Image-2.1-Turbo --omni \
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
    "true_cfg_scale": 1.0
  }' | python3 -c 'import base64,json,sys; open("latte.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

## Editing an image

Send one or more reference images (up to 10; repeat `-F image=@...` for
multi-image edits) to `POST /v1/images/edits` on the same server. As with
text-to-image on Turbo, omit `num_inference_steps` and keep `true_cfg_scale=1.0`
so the checkpoint's distilled 8-step `sample_sigmas` schedule runs unchanged:

```bash
curl -s -X POST http://localhost:8000/v1/images/edits \
  -F 'image=@latte.png' \
  -F 'prompt=place a warm croissant on a small plate beside the cup and add soft rain on a window behind it' \
  -F 'size=1024x1024' \
  -F 'seed=42' \
  -F 'true_cfg_scale=1.0' \
  | python3 -c 'import base64,json,sys; open("latte_edit.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

See [the BF16 recipe](qwen-image-2.1-bf16.md#editing-an-image) for the
`POST /v1/chat/completions` JSON `image_url` request format (omit
`num_inference_steps` inside `extra_body` on Turbo).

## Configuration notes

- **Leave the step count out.** The schedule comes from the checkpoint. Sending
  `num_inference_steps: 8` is accepted and produced a byte-identical image to
  omitting the field, so the field is redundant here; sending a *different*
  number departs from the grid the checkpoint was distilled for.
- **Turbo is not scored against the base model.** Comparing a Turbo image to a
  base-model image measures the distillation, not quality: dropping the base model
  from 20 to 8 steps already changes its output on its own, and Turbo at 8 steps
  differs from base-at-8-steps by more still. Evaluate Turbo on prompt adherence
  and preference against your own bar.
- The per-step cost is not lower than the base model's; Turbo buys *fewer* steps.
  Fixed per-request work — text encoding and VAE decode — is therefore a larger
  share of the wall here than at 20 steps.
- The checkpoint is released under the Qwen Research License. Read it before
  deploying; it is not one of the permissive licences.
- Everything in [the BF16 recipe](qwen-image-2.1-bf16.md)'s configuration notes
  applies, including `--vae-fast-path channels_last` (omit it for bitwise
  `lossless` decoding) and the mandatory `TORCHINDUCTOR_COMPILE_THREADS=1`.

Return to the [Qwen-Image recipe index](README.md).
