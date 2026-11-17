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

在 Linux 昇腾主机上，选择下表中的一个 NPU extra。每个选项都会安装 CPU 版 PyTorch 和 torchvision、
对应的 [TorchNPU 归档 wheel](https://ascend.devcloud.huaweicloud.com/pypi/torch-npu/)，以及
[HyperMulticore `0.1.0.dev0`](https://repo.mindspore.cn/pypi/weekly/simple/hyper-multicore/)。
支持的环境为 CPython 3.10–3.12、`aarch64` 或 `x86_64` 架构，要求 glibc 2.28 或更高版本。

| uv extra | PyTorch | torchvision | torch-npu |
| --- | --- | --- | --- |
| `torch-npu-2-9` | `2.9.0` | `0.24.0` | `2.9.0.post9` |
| `torch-npu-2-10` | `2.10.0` | `0.25.0` | `2.10.0.post7` |
| `torch-npu-2-11` | `2.11.0` | `0.26.0` | `2.11.0.post3` |
| `torch-npu-2-12` | `2.12.0` | `0.27.0` | `2.12.0.post3` |
| `torch-npu-2-13` | `2.13.0` | `0.28.0` | `2.13.0` |
| `torch-npu-2-14` | `2.14.0` | `0.29.0` | `2.14.0` |

### 开发依赖组

本项目设置了 `default-groups = []`，直接运行 `uv sync --locked` 时只安装 HyperParallel 及其运行时依赖。按任务添加下表中的参数，即可安装相应工具。
在昇腾环境中，可同时用 `--extra` 选择 PyTorch 和 TorchNPU 的版本组合。完整定义见 [pyproject.toml](../pyproject.toml)。

| 依赖组 | `uv sync` 参数 | 适用场景 |
| --- | --- | --- |
| `dev` | `--dev` 或 `--group dev` | 日常开发。包含 `test`、`lint` 和 `build`，可运行测试、用 `pylint` 等工具检查代码，并用 `pybind11` 构建 Indexed Dataset C++ 扩展。 |
| `test` | `--group test` | 运行单元测试和系统测试，检查覆盖率。`pytest-xdist` 支持并行执行 pytest 用例，`coverage==7.13.1` 收集覆盖率，`diff-cover` 报告变更行的覆盖率。 |
| `smoke-test` | `--group smoke-test` | 复现 PR 门禁环境。包含 `dev` 的全部依赖，另加 `smoke-test-deps` 中的八个包，如 `Flask`、`paramiko`、`scp` 和 `pytest-timeout`。 |

在仓库根目录运行以下命令，为 PyTorch 2.10 的昇腾环境安装日常开发工具。准备测试或门禁环境时，将命令末尾的 `--dev` 换成表中对应的参数。

```bash
UV_PROJECT_ENVIRONMENT=.venv-uv uv sync --locked --python 3.12 --extra torch-npu-2-10 --dev

# 在已激活 CANN 的 shell 中，激活 Python 环境。
source .venv-uv/bin/activate
```

`requirements.txt` 继续提供 pip 安装所用的运行时依赖范围。
变更依赖声明后，运行 `uv lock` 并提交更新后的 `uv.lock`。
