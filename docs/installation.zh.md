# 安装指南

[English](installation.md) | **简体中文**

HyperParallel 提供两种安装方式：

- **pip 安装**：安装已经构建好的 `hyper-parallel` 包，并通过 extras 选择运行时深度学习框架依赖。
- **源码构建**：使用 `./build.sh` 生成 whl 包。

如果只需要安装已发布的包，优先使用 `pip install`。如果需要在本机生成 whl，或需要调整 native 扩展构建配置，再使用源码构建。

## 1. 使用 pip 安装

如果已有可用的 PyTorch 环境，可在该环境中安装发行包：

```bash
pip install hyper-parallel
```

安装从网上下载的 HyperParallel wheel 时，进入下载目录，在目标 Python 环境中执行安装命令。
下面以 CPython 3.12、Linux ARM64 为例。`torch-npu-2.10` 会一并安装 PyTorch 2.10、torchvision、TorchNPU 和 HyperMulticore。
其他 NPU 版本组合见[用 uv 管理开发依赖](#5-用-uv-管理开发依赖)。

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    --find-links https://repo.mindspore.cn/pypi/weekly/simple/hyper-multicore/ \
    './hyper_parallel-1.2.0.dev0-cp312-cp312-linux_aarch64.whl[torch-npu-2.10]'
```

## 2. 从源码编译 whl 包

在仓库根目录准备构建环境。下面以 CANN 已就绪的 Linux 昇腾主机、CPython 3.12 和 PyTorch 2.10 为例。

```bash
pip install uv==0.13.10
export UV_PROJECT_ENVIRONMENT=.venv-uv
uv sync --locked --python 3.12 --extra torch-npu-2.10 --dev
source .venv-uv/bin/activate
python -I -c 'import hyper_parallel; print(hyper_parallel.__file__)'
```

最后一行应打印当前仓库下的 `hyper_parallel/__init__.py`。要构建带 Indexed Dataset C++ 扩展的 wheel，
请准备与当前 Python 匹配的开发头文件和 C++17 工具链，然后在已激活的环境中运行构建脚本。

```bash
./build.sh
```

`./build.sh` 每次重新生成 `build/native/payload/hyper_parallel`，并将本次构建成功的原生组件打入 wheel。
如果只需要打包 Python 源码，可单独运行以下命令。

```bash
uv build --wheel --python .venv-uv/bin/python
```

两种构建方式均将 wheel 写入 `dist/`。项目版本、Python ABI 和架构相同时，两个 wheel 同名。
如需同时保留两份产物，请在第二次构建前移走第一份。在目标环境中按[使用 pip 安装](#1-使用-pip-安装)安装实际生成的 wheel。

项目支持 Python 3.10–3.12，`dev` 组提供 `pybind11`。各原生组件有各自的 SDK、框架和设备要求，
其运行环境须满足 ELF 记录的 glibc、框架 ABI 及 SDK 约束。
若用仅含 Python 源码的 wheel 运行 Indexed Dataset，首次导入前需安装 `pybind11>=2.12.0` 并准备 C++ 工具链。

## 3. 按需使用 HyperMulticore

MegaMoE、MegaGate 和 MegaMHC 替换使用独立安装的
[HyperMulticore](https://github.com/mindspore-ai/hyper-multicore)。
选择 NPU extra 时会同时安装 HyperMulticore。如果已有的 pip 训练环境只安装了 HyperParallel 基础包，
先激活本机的 CANN 环境，再安装匹配的 wheel，并在启动 Python 前激活自定义 OPP：

```bash
pip install /absolute/path/to/hyper_multicore.whl
source "$(command -v hyper_multicore_set_env.bash)"
python your_program.py
```

源码构建和框架兼容要求见 HyperMulticore 构建指南。
普通 HyperParallel 功能及未启用这些替换的模型不要求安装 HyperMulticore。

## 4. 验证安装

安装完成后，可以先验证核心模块是否可导入：

```python
import hyper_parallel as hp
import importlib.metadata as metadata

print(metadata.version("hyper_parallel"))
```

## 5. 用 uv 管理开发依赖

`torch-npu-2.10` 中的 FLA、社区 Triton 和 SciPy，以及 setuptools、wheel 使用华为云 PyPI 镜像。
其他依赖保留原有包源；Triton-Ascend 使用独立的 Ascend 软件源。

在 Linux 昇腾主机上，选择下表中的一个 NPU extra。每个选项都会安装 CPU 版 PyTorch 和 torchvision、
对应的 [TorchNPU 归档 wheel](https://ascend.devcloud.huaweicloud.com/pypi/torch-npu/)，以及
[HyperMulticore `0.1.0.dev0`](https://repo.mindspore.cn/pypi/weekly/simple/hyper-multicore/)。
支持的环境为 CPython 3.10–3.12、`aarch64` 或 `x86_64` 架构，要求 glibc 2.28 或更高版本。

| uv extra | PyTorch | torchvision | torch-npu |
| --- | --- | --- | --- |
| `torch-npu-2.9` | `2.9.0` | `0.24.0` | `2.9.0.post9` |
| `torch-npu-2.10` | `2.10.0` | `0.25.0` | `2.10.0.post7` |
| `torch-npu-2.11` | `2.11.0` | `0.26.0` | `2.11.0.post3` |
| `torch-npu-2.12` | `2.12.0` | `0.27.0` | `2.12.0.post3` |
| `torch-npu-2.13` | `2.13.0` | `0.28.0` | `2.13.0` |
| `torch-npu-2.14` | `2.14.0` | `0.29.0` | `2.14.0` |

### Linear attention Triton 后端

`torch-npu-2.10` 同时安装 FLA `0.6.0` 和 Triton-Ascend `3.6.0`，与该版本的
Torch `2.10.0` / TorchNPU `2.10.0.post7` 配套。KDA/GDN 使用这个已有的设备 extra，
门禁继续按 Torch-NPU 版本选择依赖。其他设备版本组保持各自的依赖组合。

```bash
# 保证 Triton-Ascend 在社区 Triton 之后安装。
UV_PROJECT_ENVIRONMENT=.venv-linear-attention uv sync --locked --extra torch-npu-2.10 --dev --no-install-package triton-ascend
UV_PROJECT_ENVIRONMENT=.venv-linear-attention uv sync --locked --extra torch-npu-2.10 --dev --reinstall-package triton-ascend
```

Triton-Ascend 3.6 依赖社区 Triton，但会覆盖其共享的 Python 文件和本地库。
两次锁定同步保证 Ascend wheel 最后安装，也能修复已有环境中的覆盖顺序。
CI 环境初始化阶段应使用选定的 Python 检查 Ascend backend 能否加载；只检查包版本号，
不能发现 `libtriton.so` 被错误覆盖的问题。
CANN、驱动和固件需要由 CI 镜像或宿主机单独提供，不属于 `uv.lock` 的安装范围。
[TorchNPU 配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)
为当前锁定的 `torch-npu==2.10.0.post7` 列出 CANN 9.2.0；驱动和固件也需按硬件选择配套版本。
本地已有的 CANN beta 不能代替这套正式 CI 配套组合。
参见 [Triton-Ascend 安装 FAQ](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/FAQ.md)。
`smoke-test` 组只选择测试工具；FLA 和 Triton-Ascend 随 `torch-npu-2.10` 安装。
应始终显式选择设备 extra；不带 extra 的同步不会保留已有环境的 Torch 版本。
CI 安装时，将上述同步命令中的 `--dev` 换成 `--group smoke-test`。激活 CANN 后，
使用该环境的 Python 直接运行已有的 pytest 入口：

```bash
.venv-linear-attention/bin/python -m pytest -v \
    tests/torch/context_parallel/test_gdn_p2p_kv_allgather.py::test_gdn_p2p_kv_allgather \
    tests/torch/context_parallel/test_kda_rd.py::test_kda_rd_boundary_cp8 \
    tests/torch/context_parallel/test_kda_rd.py::test_kda_rd_layer_cp8 \
    tests/torch/context_parallel/test_linear_tnd.py::test_linear_tnd_npu
```

这些入口会用同一个 Python 启动分布式 worker。测试前的软件栈选择由 CI 环境初始化流程负责。

### 开发依赖组

本项目设置了 `default-groups = []`，直接运行 `uv sync --locked` 时只安装 HyperParallel 及其运行时依赖。按任务添加下表中的参数，即可安装相应工具。
在昇腾环境中，可同时用 `--extra` 选择 PyTorch 和 TorchNPU 的版本组合。完整定义见 [pyproject.toml](../pyproject.toml)。

| 任务 | 同步参数 | 安装的工具 |
| --- | --- | --- |
| 日常开发 | `--dev` 或 `--group dev` | 用 `pytest` 运行 UT 和 ST，用 `coverage` 收集覆盖率，用 `pre-commit` 和 `pylint` 检查改动，并用 `pybind11` 构建 C++ 扩展。 |
| 复现 PR 门禁环境 | `--group smoke-test` | 包含 `dev` 的全部工具，另加 `Flask`、`paramiko`、`scp` 和 `pytest-timeout` 等门禁依赖。 |

在仓库根目录运行以下命令，为 PyTorch 2.10 的昇腾环境安装日常开发工具。
要在独立环境中复现 PR 门禁，将示例中的 `.venv-uv` 换成 `.venv-smoke`，并将 `--dev` 换成 `--group smoke-test`。

```bash
UV_PROJECT_ENVIRONMENT=.venv-uv uv sync --locked --python 3.12 --extra torch-npu-2.10 --dev

# 在已激活 CANN 的 shell 中，激活 Python 环境。
source .venv-uv/bin/activate
```

`requirements.txt` 继续提供 pip 安装所用的运行时依赖范围。
变更依赖声明后，运行 `uv lock` 并提交更新后的 `uv.lock`。
