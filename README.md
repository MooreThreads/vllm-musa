<p align="center">
  <img src="assets/logo.png" alt="vLLM-MUSA" width="60%">
</p>

<h2 align="center">High-performance LLM serving on Moore Threads MUSA</h2>

<p align="center">
  <a href="README_CN.md">中文</a> ·
  <a href="https://github.com/MooreThreads/vllm-musa/issues">Issues</a> ·
  <a href="https://moorethreads.github.io/vllm-musa/">Serving recipes</a> ·
  <a href="docs/installation.md">Documentation</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>
</p>

---

*New model support images* 🔥

**vLLM**

- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:qwen38-flash-next`
- [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:glm53-flash`
- [Hy4-preview](https://huggingface.co/tencent/Hy4-preview) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:hy4-preview`
- [DiffusionGemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:jev`

**vLLM-Omni**

- [FLUX.3-Image-Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) — `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:flux3`
- [MAGI-2 Preview](https://huggingface.co/sand-ai/MAGI-2-preview) — `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:magi-2-preview`

Read the [MAGI-2 Preview on vLLM-Omni blog post](https://vllm.ai/blog/2026-10-12-magi2-preview-musa)
for the S5000 measurements, the individual PR gains, and the reproduction steps.

These model-specific tags are maintained independently of the release line; we
do not recommend production use without verifying the exact image and model
revision.

---

## About

vLLM-MUSA is the Moore Threads backend for [vLLM](https://github.com/vllm-project/vllm),
providing an OpenAI-compatible inference and serving engine for MUSA GPUs.

- v0.32.0-dev development line with the vLLM V1 engine.
- Uses the pinned MUSA stack: PyTorch/torch_musa 2.13.0.post1 (MUSA 5.2.0),
  MATE 0.2.9 and its `0.2.9+musa` wrappers. See
  [requirements/musa_private.txt](requirements/musa_private.txt) for the MUSA wheels
  and [requirements/common.txt](requirements/common.txt) for torchada and mthreads-ml-py.
  This branch remains an upgrade candidate.
- MUSA-native attention, communication, custom ops, and compilation support.
- Per-checkpoint recipes for Qwen, DeepSeek-V4-Flash, Nemotron-3.5, and
  DiffusionGemma on S5000.

## Getting started

### Install

Use the published v0.32.0 release image:

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
docker pull "${VLLM_MUSA_IMAGE}"
```

The image is built independently of this branch. Verify its installed package
versions against `requirements/musa_private.txt` and `requirements/common.txt`.
For exact branch parity, build a local image using the
[installation guide](docs/installation.md).

- [Installation and source build](docs/installation.md)
- [Docker build guide](docker/README.md)
- [Configuration reference](docs/configuration.md)

### Quickstart

```bash
vllm serve /path/to/model \
  --trust-remote-code \
  --served-model-name my-model
```

The command above assumes that `vllm` is installed and on the current
environment's `PATH`. For the release image, use the container launch shape
in the [Docker guide](docker/README.md).

The OpenAI-compatible endpoint is available at `http://localhost:8000/v1`.
For recommended tensor-parallel, scheduler, and speculative-decoding settings,
browse the [serving recipes](https://moorethreads.github.io/vllm-musa/); the
page sources live in [`docs/cookbook/`](docs/cookbook/README.md).

## Documentation

- [Serving recipes](https://moorethreads.github.io/vllm-musa/) ([sources](docs/cookbook/README.md))
- [Installation](docs/installation.md)
- [Python and OpenAI-compatible usage](docs/usage.md)
- [Configuration](docs/configuration.md)
- [Development](docs/development.md)
- [MUSA developer guide](docs/mdm-developer-guide.md)
- [Running vLLM-Omni on a pinned vLLM](docs/omni_compat.md)

## Supported release

| vLLM-MUSA | PyTorch/MUSA | Engine | Status |
|---|---|---|---|
| v0.32.0-dev | 2.13.x | V1 engine; Runner V2 where supported | Upgrade candidate |

The V1 engine may automatically select Model Runner V2 for supported model
architectures; both runners are supported on MUSA.
This branch tracks the upstream v0.32.0 commit in `third_party/PINS` and
uses the MUSA PyTorch 2.13.x stack on CPython 3.12; promote it to a supported
release only after build and model-smoke validation.

## Contributing

See the [development guide](docs/development.md) for editable installs, tests,
patch workflow, and issue reports. Contributions and bug reports are welcome
through [GitHub Issues](https://github.com/MooreThreads/vllm-musa/issues).

## Related projects

- [Moore Threads](https://www.mthreads.com/)
- [vLLM](https://github.com/vllm-project/vllm)
- [vLLM documentation](https://docs.vllm.ai/en/latest/)
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- [torchada](https://github.com/MooreThreads/torchada)
- [torch_musa](https://github.com/MooreThreads/torch_musa)
- [MATE](https://github.com/MooreThreads/mate)
- [mthreads-ml-py](https://github.com/MooreThreads/mthreads-ml-py)

## License

vLLM-MUSA is released under the [Apache License 2.0](LICENSE).
