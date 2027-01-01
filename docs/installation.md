# Installation Guide

**English** | [简体中文](installation.zh.md)

HyperParallel provides two installation methods:

- **pip installation**: Install a prebuilt `hyper-parallel` package and select runtime deep learning framework dependencies through extras.
- **Source build**: Use `./build.sh` to generate a wheel.

Prefer `pip install` when you only need a published package. Build from source when you need to generate a wheel locally or customize native extension builds.

## 1. Install with pip

Install the published package into an environment with your chosen PyTorch stack:

```bash
pip install hyper-parallel
```

To install a downloaded HyperParallel wheel, run pip from the download directory in the target Python environment.
This example uses CPython 3.12 on Linux ARM64. The `torch-npu-2.10` extra installs PyTorch 2.10, torchvision,
TorchNPU, HyperMulticore, FLA, and Triton-Ascend. See [Manage development dependencies with uv](#5-manage-development-dependencies-with-uv)
for other NPU version combinations.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --find-links https://repo.mindspore.cn/pypi/weekly/simple/hyper-multicore/ \
    './hyper_parallel-1.2.0-cp312-cp312-manylinux_2_34_aarch64.whl[torch-npu-2.10]'
```

## 2. Build a Wheel from Source

Prepare the build environment from the repository root. This example uses CPython 3.12 and PyTorch 2.10 on a Linux
Ascend host with CANN configured.

```bash
pip install uv==0.13.10
export UV_PROJECT_ENVIRONMENT=.venv-uv
uv sync --locked --python 3.12 --extra torch-npu-2.10 --dev
source .venv-uv/bin/activate
python -I -c 'import hyper_parallel; print(hyper_parallel.__file__)'
```

The last command should print the path to `hyper_parallel/__init__.py` in this checkout. To build a wheel with the
Indexed Dataset C++ extension, install the development headers for your Python version and a C++17 toolchain,
then run the build script in the activated environment.

```bash
./build.sh
```

`./build.sh` regenerates `build/native/payload/hyper_parallel` and packages the native components built in that run.
To package only the Python sources, run the following command on its own.

```bash
uv build --wheel --python .venv-uv/bin/python
```

On Linux aarch64 and x86_64, `./build.sh` uses uv to run auditwheel and patchelf in isolation and writes
the checked `manylinux_2_34` wheel to `dist/`. Running `uv build` directly produces a development wheel
without the native extension. Follow [Install with pip](#1-install-with-pip) in the target environment
using the appropriate file.

The project supports Python 3.10–3.12, and the `dev` group includes `pybind11`. Each native component has its own SDK,
framework, and device requirements. Its runtime environment must satisfy the glibc, framework ABI, and SDK constraints
recorded in the ELF binaries. To use Indexed Dataset from a source-only wheel, install `pybind11>=2.12.0` and prepare
a C++ toolchain before the first import.

### Optional Ascend C precompilation

On Ascend 950, DTensor global random initialization builds the Philox extension on first use by default.
To deploy on training nodes without compilers, build a wheel in a matching environment.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh --with-ascendc
```

Both build modes share the CANN patch and cache and require `patch`, `bisheng` and a C++20 compiler.
The tested environment uses CANN 9.2.0, PyTorch 2.15 and torch_npu 2.15. Load the same CANN release
on the target and match the build's PyTorch, torch_npu and C++ ABI. The wheel leaves these runtime
dependencies external. See [global random initialization](api/api_reference.md#manual_seed).

## 3. Optional HyperMulticore Integration

MegaMoE, MegaGate and MegaMHC replacements use the separately installed
[HyperMulticore](https://github.com/mindspore-ai/hyper-multicore) package. The NPU extras install HyperMulticore. In an existing pip-managed environment with a base HyperParallel
installation, activate your local CANN environment, install a compatible wheel, and activate the custom OPP before starting Python:

```bash
pip install /absolute/path/to/hyper_multicore.whl
source "$(command -v hyper_multicore_set_env.bash)"
python your_program.py
```

HyperMulticore's build guide describes source builds and framework compatibility. Ordinary HyperParallel operations
and models without these replacements do not require HyperMulticore.

## 4. Verify the Installation

After installation, first verify that the core module imports successfully:

```python
import hyper_parallel as hp
import importlib.metadata as metadata

print(metadata.version("hyper_parallel"))
```

## 5. Manage Development Dependencies with uv

FLA, community Triton, and SciPy in `torch-npu-2.10`, plus setuptools and wheel, use the Huawei Cloud PyPI mirror.
Triton-Ascend comes from the Ascend package repository.

On Linux Ascend hosts, choose one NPU extra. Each installs CPU builds of PyTorch and torchvision, the matching
[TorchNPU archive wheel](https://ascend.devcloud.huaweicloud.com/pypi/torch-npu/), and
[HyperMulticore `0.1.0.dev0`](https://repo.mindspore.cn/pypi/weekly/simple/hyper-multicore/).
The supported environment is CPython 3.10–3.12 on `aarch64` or `x86_64` with glibc 2.28 or later.

| uv extra | PyTorch | torchvision | torch-npu |
| --- | --- | --- | --- |
| `torch-npu-2.9` | `2.9.0` | `0.24.0` | `2.9.0.post9` |
| `torch-npu-2.10` | `2.10.0` | `0.25.0` | `2.10.0.post7` |
| `torch-npu-2.11` | `2.11.0` | `0.26.0` | `2.11.0.post3` |
| `torch-npu-2.12` | `2.12.0` | `0.27.0` | `2.12.0.post3` |
| `torch-npu-2.13` | `2.13.0` | `0.28.0` | `2.13.0` |
| `torch-npu-2.14` | `2.14.0` | `0.29.0` | `2.14.0` |

### Linear-attention Triton backend

On Linux, `torch-npu-2.10` selects FLA `0.6.0` and Triton-Ascend `3.6.0`.
Use the [CANN 9.2.0 stack for TorchNPU 2.10.0.post7](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md).
The host or CI image provides CANN, the device operator package, the driver and firmware.

[Triton-Ascend shares files with Triton](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/FAQ.md),
including `triton/_C/libtriton.so`. An environment can have both locked versions and still load the wrong library.
For a clean CI environment, install Triton first and overlay Triton-Ascend last. Keep the interpreter, extra,
dependency groups and any other exclusions identical in both commands. Set `UV_PROJECT_ENVIRONMENT` to the
environment used by the test runner. Activate CANN before checking imports.

```bash
set -e
export UV_PROJECT_ENVIRONMENT=.venv-smoke
args=(--python 3.11 --extra torch-npu-2.10 --group smoke-test)
uv sync --locked "${args[@]}" --no-install-package triton-ascend
uv sync --frozen "${args[@]}" --reinstall-package triton-ascend
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'from triton._C.libtriton.ascend import ir; import fla'
```

The first command verifies the lockfile. The second uses that same lockfile and targets Triton-Ascend.
For a previously verified environment, run `uv sync --locked "${args[@]}"` and check the import again.
If Triton changed or the Ascend extension is missing, repeat the second command and recheck before testing.
For development, replace `--group smoke-test` with `--dev` in both commands.

### Development dependency groups

With `default-groups = []`, `uv sync --locked` installs HyperParallel and its runtime dependencies by default.
Add a flag from the table to install the tools for your task. On Ascend, combine it with `--extra` to select a PyTorch and TorchNPU version pair.
See the [group definitions in pyproject.toml](../pyproject.toml).

| Task | Sync flag | Tools installed |
| --- | --- | --- |
| Day-to-day development | `--dev` or `--group dev` | Run unit and system tests with `pytest`, collect coverage with `coverage`, check changes with `pre-commit` and `pylint`, and build C++ extensions with `pybind11`. |
| Reproduce the PR gate | `--group smoke-test` | Includes all `dev` tools plus gate dependencies such as `Flask`, `paramiko`, `scp`, and `pytest-timeout`. |

From the repository root, use the following command for day-to-day development on Ascend with PyTorch 2.10.
To reproduce the PR gate in a separate environment, replace `.venv-uv` with `.venv-smoke` and `--dev` with `--group smoke-test` in the example.

```bash
UV_PROJECT_ENVIRONMENT=.venv-uv uv sync --locked --python 3.12 --extra torch-npu-2.10 --dev

# Activate the Python environment in a shell with CANN already active.
source .venv-uv/bin/activate
```

`requirements.txt` remains the source of runtime dependency ranges for pip installation.
After changing dependency declarations, run `uv lock` and commit the updated `uv.lock`.
