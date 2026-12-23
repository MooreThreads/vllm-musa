<p align="center">
  <img src="assets/logo.png" alt="vLLM-MUSA" width="60%">
</p>

<h2 align="center">面向摩尔线程（Moore Threads）MUSA 的高性能大语言模型服务</h2>

<p align="center">
  <a href="README.md">英文版</a> ·
  <a href="https://github.com/MooreThreads/vllm-musa/issues">问题反馈</a> ·
  <a href="https://moorethreads.github.io/vllm-musa/">服务配置示例（英文）</a> ·
  <a href="docs/installation-cn.md">文档</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="许可证"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>
</p>

---

*新模型支持镜像* 🔥

**vLLM**

- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:qwen38-flash-next`
- [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:glm53-flash`
- [Hy4-preview](https://huggingface.co/tencent/Hy4-preview) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:hy4-preview`
- [DiffusionGemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) — `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:jev`

**vLLM-Omni**

- [FLUX.3-Image-Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) — `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:flux3`
- [MAGI-2 Preview](https://huggingface.co/sand-ai/MAGI-2-preview) — `registry.mthreads.com/mcconline/inference/vllm/vllm-omni:magi-2-preview`

关于 MAGI-2 Preview 在 S5000 上的测量数据、各项 PR 的收益与复现步骤，请阅读
[博客：MAGI-2 Preview on vLLM-Omni](https://vllm.ai/blog/2026-10-12-magi2-preview-musa)。

这些模型专用标签独立于当前分支维护；不建议在未核对确切镜像和模型版本的情况下用于生产。

---

## 项目简介

vLLM-MUSA 是摩尔线程为 [vLLM](https://github.com/vllm-project/vllm) 提供的后端，
为 MUSA GPU 提供 OpenAI 兼容接口的推理服务引擎。

- 基于 `releases/v0.36.0` 分支快照，采用 vLLM V1 引擎及模型运行器 V2。
- 使用固定的 MUSA 软件栈：PyTorch/torch_musa 2.13.0.post1（MUSA 5.2.0）、
  MATE 0.2.9 及其 `0.2.9+musa` 兼容包。MUSA wheel 版本见
  [requirements/musa_private.txt](requirements/musa_private.txt)，torchada 和
  mthreads-ml-py 版本见 [requirements/common.txt](requirements/common.txt)。
  当前分支仍属于升级候选版本。
- 提供 MUSA 原生注意力机制、通信、自定义算子和编译支持。
- 针对 S5000 上 Qwen、DeepSeek-V4-Flash、Nemotron-3.5 和 DiffusionGemma 的各个模型检查点提供配置示例。

## 快速开始

### 安装

使用已发布的 v0.32.0 正式镜像：

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
docker pull "${VLLM_MUSA_IMAGE}"
```

该镜像独立于当前分支构建。请对照 `requirements/musa_private.txt` 和
`requirements/common.txt` 核对镜像内已安装的软件包版本。需要与当前分支完全一致时，
请按照[安装指南](docs/installation-cn.md)构建本地镜像。

- [安装与源码构建指南](docs/installation-cn.md)
- [Docker 构建指南（英文）](docker/README.md)
- [配置参考（英文）](docs/configuration.md)

### 快速启动

```bash
vllm serve /path/to/model \
  --trust-remote-code \
  --served-model-name my-model
```

上面的命令假设 `vllm` 已安装并位于当前环境的 `PATH` 中；使用正式镜像时，请参阅
[Docker 构建指南（英文）](docker/README.md)中的容器启动方式。

OpenAI 兼容接口地址为 `http://localhost:8000/v1`。
推荐的张量并行、调度器和推测解码参数请参阅
[服务配置示例（英文）](https://moorethreads.github.io/vllm-musa/)，源文件在
[`docs/cookbook/`](docs/cookbook/README.md)。

## 文档

- [服务配置示例（英文）](https://moorethreads.github.io/vllm-musa/)（[源文件](docs/cookbook/README.md)）
- [安装](docs/installation-cn.md)
- [Python 与 OpenAI 兼容接口用法](docs/usage-cn.md)
- [配置（英文）](docs/configuration.md)
- [开发指南（英文）](docs/development.md)
- [MUSA 开发者指南（英文）](docs/mdm-developer-guide.md)

## 支持版本

| vLLM-MUSA | PyTorch/MUSA | 引擎 | 状态 |
|---|---|---|---|
| v0.36.0-dev | 2.13.x | V1 引擎；模型运行器 V2 | 开发快照 |

正式版 v0.36.0 发布前，`third_party/PINS` 固定上游 `releases/v0.36.0` 的具体提交，
不使用浮动分支或 RC 标签。当前分支使用 CPython 3.12 上的 MUSA
PyTorch 2.13.x 软件栈；只有完成构建和模型冒烟测试后，才能将其提升为正式支持版本。

## 贡献

可编辑安装、测试、补丁流程和问题反馈方式请参阅[开发指南（英文）](docs/development.md)。
欢迎通过 [GitHub 问题反馈](https://github.com/MooreThreads/vllm-musa/issues)
提交问题或参与贡献。

## 相关项目

- [Moore Threads](https://www.mthreads.com/)
- [vLLM](https://github.com/vllm-project/vllm)
- [vLLM 文档](https://docs.vllm.ai/en/latest/)
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- [torchada](https://github.com/MooreThreads/torchada)
- [torch_musa](https://github.com/MooreThreads/torch_musa)
- [MATE](https://github.com/MooreThreads/mate)
- [mthreads-ml-py](https://github.com/MooreThreads/mthreads-ml-py)

## 许可证

vLLM-MUSA 采用 [Apache 2.0 许可证](LICENSE)。
