# 安装

这里介绍 vLLM-MUSA 的详细安装方式；模型启动参数请先查看
[服务配置示例（英文）](cookbook/README.md)。

## 环境要求

- x86_64 Linux、CPython 3.12（固定版本的 MUSA wheel 针对这一组合发布）。
- 配备兼容 MUSA 驱动和工具包的摩尔线程（Moore Threads）GPU。
- vLLM-MUSA v0.32.0-dev 及对应的 PyTorch/MUSA wheel。

v0.32.0-dev 依赖栈使用 PyTorch 2.13.x。驱动、工具包和 wheel 应来自同一版本系列。

## 软件包索引

安装过程使用两个软件包索引：

| 索引 | 提供内容 |
|---|---|
| 摩尔线程 | [requirements/musa_private.txt](../requirements/musa_private.txt) 中的 `torch`、`torch_musa`、MATE 及其兼容包、`triton` 等 MUSA wheel |
| 公共 PyPI | `torchada`、普通构建/运行依赖以及内置 vLLM 所需的依赖 |

当前分支将 `mate` 和 `mate-mubin` 固定为 `0.2.9`，配套的五个兼容包
（`flash_attn_3`、`flash_mla`、`deep-gemm`、`flashinfer-python` 和 `sageattention`）
使用 `0.2.9+musa`。构建镜像时，校验脚本从 MATE 的 wheel 元数据中读取
`tilelang-musa` 的预期版本。

请先使用摩尔线程索引和 `--no-deps` 安装 MUSA wheel；否则未固定版本的
`torch` 可能会解析为公共 CUDA wheel，而不是 MUSA wheel。

## 容器

最快的启动方式是使用已发布的 v0.32.0 正式镜像：

```bash
export VLLM_MUSA_IMAGE=registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0
docker pull "${VLLM_MUSA_IMAGE}"
```

该 registry tag 独立于当前分支发布，可能使用不同的依赖版本。请将镜像内已安装的
软件包版本与分支固定版本核对；需要完全一致时，请使用下文构建的本地镜像。

镜像以 `vllm serve` 为入口点；在模型路径后追加
[服务配置示例（英文）](cookbook/README.md)中的引擎参数，并为 `docker run`
配置部署环境所需的 MUSA 运行时和模型卷参数。

需要源码构建时，在仓库根目录运行 `bash docker/build_image.sh`。需要带可编辑
源码的测试/调试镜像请使用 `--target test`，需要带打包 wheel 的命令行镜像请使用
`--target final`。构建参数和兼容性说明见
[docker/README.md](../docker/README.md)。

## 源码安装

MUSA wheel 位于摩尔线程软件包索引中。对于 v0.32.0 开发系列，请克隆对应的
源码分支（也可以替换为部署所用的确切 release tag 或 commit），再安装
MUSA wheel 和公共依赖：

```bash
git clone --branch v0.32.0-dev --single-branch \
  https://github.com/MooreThreads/vllm-musa.git
cd vllm-musa

export MUSA_PIP_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
export PYPI_INDEX_URL=https://pypi.org/simple

pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r requirements/musa_private.txt
pip install --index-url "${PYPI_INDEX_URL}" \
  -r requirements/build.txt -r requirements/common.txt

# MATE 和它的 wrappers 从 third_party/PINS 中的固定提交源码构建。该步骤
# 同时会从 MATE metadata 生成完整依赖，并按 MUSA 索引和公共索引拆分。
# 其中 tilelang-musa 仍保留 metadata 中的精确版本。
python docker/build_mate_packages.py \
  --pins third_party/PINS --requirements /tmp/mate-built-requirements.txt \
  --private-requirements requirements/musa_private.txt \
  --source-dir /tmp/mate-source --wheel-dir /tmp/mate-wheels \
  --prepare-only
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  -r /tmp/mate-build-private-dependencies.txt
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  --extra-index-url "${PYPI_INDEX_URL}" \
  -r /tmp/mate-build-tilelang-dependencies.txt
python -m pip install --index-url "${PYPI_INDEX_URL}" \
  -r /tmp/mate-build-public-dependencies.txt
python docker/build_mate_packages.py \
  --pins third_party/PINS --requirements /tmp/mate-built-requirements.txt \
  --source-dir /tmp/mate-source --wheel-dir /tmp/mate-wheels \
  --build-only
python -m pip install --no-deps /tmp/mate-wheels/*.whl

export PIP_INDEX_URL="${PYPI_INDEX_URL}"
pip install .[musa] --no-build-isolation -v
```

在已有环境中，请先将 torchada 升级到 `requirements/common.txt` 固定的版本：`setup.py` 在构建时导入 `torchada.arch`。

构建时会从 github.com 获取固定版本的 vLLM、FlashInfer 和 DeepSelect 提交（不含历史，DeepSelect 另取其 mutlass 子模块），
默认经由 `https://gh-proxy.org/` 代理。设置 `VLLM_MUSA_GIT_PROXY=0` 可直连
github.com，也可以将其设为其他镜像前缀，详见
[配置参考（英文）](configuration.md#third-party-source-clones)。

开发时使用可编辑安装：

```bash
pip install -e . --no-build-isolation -v
```

`pip install -e .` 是开发模式，会保留当前仓库和
`third_party/vllm` 的可编辑源码路径。生产镜像使用打包后的
`vllm-musa` wheel，不使用 editable source path；需要源码调试时请使用
Docker 的 `--target test`。

验证插件：

```bash
python -c "from vllm_musa import musa_platform_plugin; print('MUSA plugin loaded')"
python -c "from vllm_musa.platform import mtml_available; print(mtml_available)"
```

`requirements/musa_private.txt` 是 MUSA 软件栈的版本来源，不要用同名的公共
CUDA wheel 替换。

## 设备可见性

启动服务前设置 `MUSA_VISIBLE_DEVICES`；它是插件使用的权威设备列表：

```bash
export MUSA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

ccache、原生编译器和构建排障说明见
[配置参考（英文）](configuration.md)。
