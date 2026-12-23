# 安装

这里介绍 vLLM-MUSA 的详细安装方式；模型启动参数请先查看
[服务配置示例（英文）](cookbook/README.md)。

## 环境要求

- x86_64 Linux、CPython 3.12（固定版本的 MUSA wheel 针对这一组合发布）。
- 配备兼容 MUSA 驱动和工具包的摩尔线程（Moore Threads）GPU。
- `third_party/PINS` 中固定的 vLLM `releases/v0.36.0` 分支快照及配套 PyTorch/MUSA wheel。

MUSA 构建使用 `requirements/musa_private.txt` 固定的 PyTorch 与 torch_musa
`2.13.0.post1+musa5.2.0`，不能替换成上游 CPU CI 使用的 wheel。

## 软件包索引

安装过程使用两个软件包索引：

| 索引 | 提供内容 |
|---|---|
| 摩尔线程 | [requirements/musa_private.txt](../requirements/musa_private.txt) 中的 `torch`、`torch_musa`、`triton` 等 MUSA runtime wheel |
| 公共 PyPI | `torchada`、普通构建/运行依赖以及内置 vLLM 所需的依赖 |

当前分支只固定一个 MATE commit。构建镜像时，脚本会从该 checkout 中发现每个 PEP 517 项目，本地构建 core、MUBIN 和全部 wrappers，并从生成 wheel 的 metadata 读取依赖。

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

请从本分支的源码根目录开始验证候选版本，不能用已发布的 0.32.0 镜像代替。
先核对 `VLLM_TAG` 和 `VLLM_COMMIT`，再依次安装摩尔线程的 MUSA wheel 和公共依赖：

```bash
grep '^VLLM_' third_party/PINS

export MUSA_PIP_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
export PYPI_INDEX_URL=https://pypi.org/simple

pip install --no-deps --index-url "${MUSA_PIP_INDEX_URL}" \
  -r requirements/musa_private.txt
pip install --index-url "${PYPI_INDEX_URL}" \
  -r requirements/build.txt -r requirements/common.txt

# 从固定 checkout 构建 MATE core、MUBIN 和全部 wrappers。命令只从最终 wheel
# metadata 读取依赖，并生成按索引拆分的依赖文件。
python docker/build_mate_packages.py \
  --pins third_party/PINS --requirements /tmp/mate-built-requirements.txt \
  --wheel-requirements /tmp/mate-built-wheel-requirements.txt \
  --private-requirements requirements/musa_private.txt \
  --source-dir /tmp/mate-source --wheel-dir /tmp/mate-wheels
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  --no-deps --only-binary=:all: -r /tmp/mate-build-private-dependencies.txt
python -m pip install --index-url "${MUSA_PIP_INDEX_URL}" \
  --no-deps --only-binary=:all: -r /tmp/mate-build-tilelang-dependencies.txt
python docker/install_mate_dependencies.py \
  --distribution tilelang-musa \
  --private-requirements requirements/musa_private.txt \
  --output /tmp/mate-tilelang-public-dependencies.txt
python -m pip install --index-url "${PYPI_INDEX_URL}" \
  -r /tmp/mate-tilelang-public-dependencies.txt \
  -r /tmp/mate-build-public-dependencies.txt
python -m pip install --no-index --force-reinstall --no-deps /tmp/mate-wheels/*.whl

export PIP_INDEX_URL="${PYPI_INDEX_URL}"
pip install . --no-build-isolation -v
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
