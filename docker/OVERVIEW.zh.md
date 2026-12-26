# HyperParallel Atlas 镜像

> [English](https://github.com/mindspore-ai/hyper-parallel/blob/master/docker/OVERVIEW.md) | 中文

## 快速参考

| 项目 | 入口 |
| --- | --- |
| 项目与维护者 | [HyperParallel 仓库](https://github.com/mindspore-ai/hyper-parallel) · [代码维护者](https://github.com/mindspore-ai/hyper-parallel/blob/master/CODEOWNERS) |
| 使用方式 | 在仓库根目录运行 `bash docker/build.sh -t 910b`，默认构建上游 `master`。 |
| 构建配方与脚本 | [Dockerfile][dockerfile] · [build.sh](https://github.com/mindspore-ai/hyper-parallel/blob/master/docker/build.sh) |
| 上游镜像 | [官方镜像仓库](https://www.hiascend.com/developer/ascendhub) · [TorchNPU 镜像](https://www.hiascend.com/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) · [CANN 镜像](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884) |
| 文档与社区 | [HyperParallel 文档](https://github.com/mindspore-ai/hyper-parallel/blob/master/README.zh.md) · [CANN 文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/index/index.html) · [Atlas 开发者社区](https://www.hiascend.com/developer) |
| 问题反馈 | [HyperParallel Issues](https://github.com/mindspore-ai/hyper-parallel/issues) |

## HyperParallel

在 Atlas 上使用 HyperParallel 运行分布式 PyTorch 训练。镜像在 TorchNPU（PTA）基座上安装 HyperParallel wheel、Indexed Dataset 扩展及运行依赖。有配套官方 PTA 镜像时直接使用该基座，其余受支持的 Python 版本通过 CANN 镜像和配套的 PyTorch、TorchNPU wheel 组装基座。

## 支持的 Tags 及 Dockerfile 链接

标签目录按 CANN 版本列出当前支持的组合。表中是按配方记录的源码提交生成的本地构建标签。如需查看最新 `master` 或所选提交实际生成的镜像名，使用 `bash docker/build.sh --tags -t 910b -o ubuntu22.04` 并传入所需的构建参数。[Supported Tags（完整标签列表）][supported-tags]

### Tag 规范

`v{HyperParallel版本}-cann{CANN版本}-torch_npu{PTA版本}-{芯片}-{操作系统}-py{Python版本}-{CPU架构}-g{源码提交}`

| 字段 | 示例值 | 说明 |
| --- | --- | --- |
| HyperParallel | `v1.2.0.dev0` | HyperParallel wheel 版本 |
| CANN | `cann9.2.0`、`cann9.1.0` | CANN 工具包版本 |
| PTA | `torch_npu2.9.0.post9` | TorchNPU 安装包版本 |
| 芯片 | `910b`、`a3`、`950` | 分别对应 Atlas A2、Atlas A3、950PR/DT |
| 操作系统 | `ubuntu22.04`、`openeuler24.03` | 基础操作系统发行版本 |
| Python | `py3.10`、`py3.11`、`py3.12` | Python 主次版本 |
| CPU 架构 | `arm64`、`amd64` | Linux 平台，每个架构对应独立标签 |
| 源码提交 | `g0123456789ab` | 构建 HyperParallel wheel 所用提交号的前 12 位 |

<!-- BEGIN generated image tags -->

### CANN 9.2.0 默认软件栈的 Tags

| Tag | Dockerfile | 镜像内容 |
| --- | --- | --- |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | 官方 PTA 基座与 HyperParallel |

[supported-tags]: https://github.com/mindspore-ai/hyper-parallel/blob/9bf8235ca2c5f9a8410dc418e8786875865e45d3/docker/supported_tags.md

<!-- END generated image tags -->

### 支持的软件栈

<!-- BEGIN generated support matrix -->

| CANN | PyTorch | torch_npu (PTA) | Python | 操作系统 | 芯片 |
| --- | --- | --- | --- | --- | --- |
| 9.2.0 | 2.9.0 | 2.9.0.post9 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.7.1 | 2.7.1.post11 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.10.0 | 2.10.0.post7 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.11.0 | 2.11.0.post3 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.12.0 | 2.12.0.post3 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.13.0 | 2.13.0 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.2.0 | 2.14.0 | 2.14.0 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.1.0 | 2.9.0 | 2.9.0.post8 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.1.0 | 2.7.1 | 2.7.1.post10 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.1.0 | 2.10.0 | 2.10.0.post6 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.1.0 | 2.11.0 | 2.11.0.post2 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |
| 9.1.0 | 2.12.0 | 2.12.0.post2 | 3.10, 3.11, 3.12 | ubuntu22.04, openeuler24.03 | 910b, a3, 950 |

脚本默认使用 CANN 9.2.0、Python 3.12 和 PTA 2.9.0.post9。 [HyperParallel 依赖锁文件](https://github.com/mindspore-ai/hyper-parallel/blob/master/uv.lock)

[hyper-parallel-training]: https://github.com/mindspore-ai/hyper-parallel/blob/master/examples/training_demo/deepseek_v41/deepseek_v41_quick_start.md

<!-- END generated support matrix -->

CANN 9.2.0 和 9.1.0 的 Python 3.12 均使用官方 PTA 镜像。Python 3.10 和 3.11 使用对应的 CANN 镜像，并安装适配解释器和 CPU 架构的 PyTorch CPU 与 TorchNPU wheel。HyperParallel wheel 使用基座自带的解释器编译。[TorchNPU 版本配套](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)

## 快速开始

### 前置要求

- **构建主机。** 使用装有 Bash 4+、GNU coreutils、Git 和 Docker 的 Linux 主机。镜像构建可在纯 CPU 主机上完成，Python 由基座提供。跨架构构建需要为目标架构配置模拟环境。生成和校验文档或发布镜像时，还需 awk 和 GNU diffutils。
- **Atlas 运行主机。** 安装与所选 CANN 版本兼容的宿主机 NPU 驱动与固件。使用自动设备挂载时，在 Docker 中配置 `ascend` 运行时。[驱动与固件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0005.html) · [版本配套查询](https://www.hiascend.com/developer/download/compatibility)

### 如何本地构建

在 `docker/` 的上一级目录执行以下命令。

`bash docker/build.sh -t 910b` 会解析一次上游 `master`，双系统使用同一完整提交。

<!-- BEGIN generated build example -->

```bash
bash docker/build.sh -t 910b -o ubuntu22.04
```

<!-- END generated build example -->

构建成功后，脚本会打印一行 `IMAGE=hyper-parallel:…`。将输出的完整一行复制到当前终端执行，后面的运行和二次开发命令就可以用 `"$IMAGE"` 引用刚构建的本地镜像。

| 脚本参数 | 取值与默认行为 |
| --- | --- |
| `-t`、`--npu-type`（也可用 `-c`、`--chip`） | 构建必填。A2 用 `a2` 或 `910b`，A3 用 `a3`，950PR/DT 用 `a5` 或 `950`。 |
| `-o`、`--os` | `ubuntu22.04` 或 `openeuler24.03`。省略时构建双系统。 |
| `-a`、`--arch` | 默认使用宿主机架构。支持 `arm64`/`aarch64`、`amd64`/`x86_64`。 |
| `--python-version` | 支持 3.10、3.11、3.12。默认使用官方 PTA 镜像中的 3.12。 |
| `--hyper-parallel-branch NAME` 或 `--hyper-parallel-commit SHA` | 选择官方 HyperParallel 分支或完整的 40 位提交号。默认使用 `master`，脚本每次只解析一次分支。 |
| `--hyper-parallel-version V` | 指定预期的 wheel 版本，默认为所选提交的 `setup.py` 版本。 |
| `--cann-version` | 支持 `9.2.0`（默认）和 `9.1.0`。只指定 PTA 版本时，脚本选择与其配套的 CANN。9.1.0 默认配套 PyTorch 2.9.0 和 PTA 2.9.0.post8。 |
| `--torch-version` | 指定所选 CANN 行中的 PyTorch 版本，脚本自动匹配 PTA。 |
| `--pta-version`、`--torch-npu-version` | 同一参数的两种写法，均使用完整 PTA 包版本。同时指定 PyTorch 时两者须匹配。 |
| `--tags`、`--print-command` | 分别打印镜像名、可直接执行的 `docker build` 命令。命令包含基座标签和完整源码提交。 |
| `--no-cache`、`--network MODE` | 禁用 Docker 构建缓存，或设置构建期间的网络模式（例如 `host`）。 |
| `--push` | 使用配方固定源码构建双系统，均成功后推送到 Quay。需要写权限，请省略 `--os`。 |
| `--docs`、`--check`、`--export DIR` | 生成或检查双语概述和标签目录。`--export DIR` 导出固定源码提交对应的构建配方、标签目录和逐镜像的双语概述。 |
| `-h`、`--help` | 显示帮助。 |

例如，在 910B 上构建 Ubuntu、Python 3.10 和 PyTorch 2.10.0 的组合。

```bash
bash docker/build.sh -t 910b -o ubuntu22.04 --python-version 3.10 --torch-version 2.10.0
```

要构建 Atlas A2 的 openEuler 镜像并使用 CANN 9.1.0 的默认框架版本，运行以下命令。

```bash
bash docker/build.sh -t 910b -o openeuler24.03 --cann-version 9.1.0
```

脚本按配套参数拼接已发布的 `torch-npu:{PTA}-cann{CANN}-{芯片}-{系统}-py{Python}`，或用于组装 PTA 的 `cann:{CANN}-{芯片}-{系统}-py{Python}`。Docker 按 `--platform` 选择 CPU 架构。

直接使用 `docker build` 时，可通过 `BASE_IMAGE` 传入基座引用，附加 `@sha256:<digest>` 可固定基座内容。`pta` 阶段为 wheel 构建和成品提供框架环境。若需单独构建可复用的 PTA 基座，使用 `--print-command` 打印的命令，添加 `--target pta` 并指定输出标签。Docker 18.09 原生构建可省略 `--platform`。

用 `HYPER_PARALLEL_COMMIT` 或 `HYPER_PARALLEL_BRANCH` 选择源码。原生构建默认使用 `master`，可用 `--no-cache` 刷新分支，或指定完整提交以复用缓存。可用 `HYPER_PARALLEL_VERSION` 校验 wheel 版本，成品在 `/etc/hyper-parallel-revision` 记录完整提交号。

直接用 Docker 构建默认的 910B / Ubuntu 镜像时，可自行命名并用该名称运行。

```bash
docker build --no-cache -f docker/Dockerfile -t hyper-parallel:dev docker/
IMAGE=hyper-parallel:dev
```

#### 软件依赖与网络访问

| 阶段 | 软件或资源 | 需要访问的站点 |
| --- | --- | --- |
| 拉取基座（Docker 守护进程） | 与所选组合匹配的公开 PTA 或 CANN 镜像 | HTTPS 443，`swr.cn-south-1.myhuaweicloud.com` 及镜像层重定向的 `*.obs.cn-south-1.myhuaweicloud.com` |
| 获取 uv（Docker 守护进程） | 从 Astral 官方多架构镜像提取 `uv`，固定为 0.13.10 | HTTPS 443，`ghcr.io` 及镜像层重定向的 `*.githubusercontent.com`。 |
| 组装 PTA 基座 | 与 CANN 镜像的 Python 和 CPU 架构对应的 PyTorch CPU 与 TorchNPU wheel | PyTorch 使用 `download.pytorch.org` 及 `download-r2.pytorch.org`，TorchNPU 使用下方的 PyPI 站点，均为 HTTPS 443。 |
| 获取源码、编译 wheel | 构建主机使用 Git 解析分支。构建阶段使用 Git、C++、Make、setuptools、wheel 和 pybind11。 | HTTPS 443，访问 `github.com` 解析分支并获取源码。已知完整提交时，可从 `gitcode.com` 官方镜像获取同一提交。 |
| 安装 Python 包 | uv 读取所选源码提交的 `uv.lock`，将运行依赖安装到 `/opt/hyper-parallel` 并校验依赖关系。Python 直接使用 PTA 基座的 PyTorch 和 TorchNPU。 | HTTPS 443，`pypi.org`、`files.pythonhosted.org`。 |
| 补装系统工具（按需） | 发行版签名的 Ubuntu 或 openEuler 软件包 | Ubuntu 通常通过 HTTP 80 访问 `ports.ubuntu.com`（arm64）或 `archive.ubuntu.com`、`security.ubuntu.com`（amd64）。openEuler 通过 HTTPS 443 访问 `repo.openeuler.org`、`repo.openeuler.openatom.cn`、`mirrors.openeuler.org` 及其 metalink 返回的软件源。 |
| 在 NPU 主机运行 | 配套的 Atlas 硬件和宿主机驱动。使用 `ascend` 运行时自动挂载设备，或用 `runc` 手动映射。 | 本地镜像可断网执行单卡示例。多机训练需配置参与主机间的通信。 |

构建机与设备机分开时，可用 `docker save -o hyper-parallel.tar "$IMAGE"` 导出，传输后用 `docker load -i hyper-parallel.tar` 导入。拉取镜像需要代理时，请为 Docker 守护进程配置代理。构建容器内的下载可使用 Docker 客户端代理配置，或在原生 `docker build` 命令中传入 `--build-arg HTTPS_PROXY`、`--build-arg HTTP_PROXY`。

构建阶段用 `uv sync --frozen --only-group build` 准备原生扩展编译工具，再从同一份锁文件导出运行依赖的版本和哈希。成品镜像包含模型注册所需的 Pillow。对于引入锁文件之前的提交，uv 从生成的 wheel 解析依赖。模型专用算子按对应训练样例另行准备。[DeepSeek V4.1 快速启动][hyper-parallel-training]

### 运行 HyperParallel 容器

容器启动时会显示 HyperParallel 版本和镜像许可。在 CPU 主机上可用下列命令进入 Bash，再运行 `python3 -I -c 'from importlib.metadata import version; print(*(version(p) for p in ("hyper-parallel", "torch", "torch-npu")))'` 查看三个软件包的版本。输入 `exit` 退出。

```bash
docker run -it --rm --runtime=runc "$IMAGE" /bin/bash
```

在宿主机上执行以下命令，可断网验证 HyperParallel 和原生扩展能否导入。无需 NPU，CPU 求和结果应为 `6`。

```bash
docker run --rm --network=none --runtime=runc -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$IMAGE" \
  python3 -I -c 'import torch, hyper_parallel; from hyper_parallel.data.offline import _indexed_helpers_cpp; print(torch.arange(4).sum().item())'
```

在已安装配套驱动并配置 `ascend` 运行时的 Atlas 主机上，先确认目标卡可分配给新容器。可用 `npu-smi info` 查看负载，使用独占设备时还需检查现有容器的设备分配。以下以物理卡 1 为例，从业务项目目录启动命名容器，并把当前源码挂到 `/workspace`。

```bash
docker run -it --rm --name hyper-parallel-dev --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 -v "$PWD:/workspace" -w /workspace "$IMAGE" bash
```

保持首个终端运行。在宿主机的第二个终端进入同一容器，退出首个 Bash 后 Docker 会自动删除容器。

```bash
docker exec -it hyper-parallel-dev bash
```

在容器内查看设备并验证计算。单卡示例中 `npu:0` 是容器内的逻辑卡号，Python 输出 `1 6`。

```bash
npu-smi info -l
python3 -c 'import torch, hyper_parallel; print(torch.npu.device_count(), torch.arange(4, device="npu:0").sum().item())'
```

如果 `npu-smi` 返回 `-8020`（设备占用），请检查其他容器是否独占该卡。选择宿主机上可分配的物理卡，修改卡号后重新启动容器。

#### 使用标准 runc 手动挂载 NPU

也可从宿主机用 `runc` 启动。以下是 A2/910B、物理卡 `/dev/davinci1`、驱动安装于 `/usr/local/Ascend/driver` 的示例。按宿主机的设备节点和安装路径调整，进入后可执行上面的设备检查。

```bash
docker run -it --rm --runtime=runc \
  --device=/dev/davinci1 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$PWD:/workspace" -w /workspace "$IMAGE" /bin/bash
```

| 按需参数 | 用途 |
| --- | --- |
| `-v /data/my-dataset:/data:ro` | 将示例源路径换成自己的数据目录。代码通过 `$PWD:/workspace` 读写。 |
| `--network host`、`--ipc=host` | 分别共享宿主机网络和 IPC，按分布式作业的网络与共享内存要求选择。 |
| `--privileged` | 在允许特权容器的主机上授予全部宿主设备访问权，可配合 `-e ASCEND_RT_VISIBLE_DEVICES=1` 指定 PyTorch 使用物理卡 1。`npu-smi` 仍可列出全部卡。 |

要从宿主机执行断网检查，以下示例使用物理卡 0，输出 `6`。

```bash
docker run --rm --network=none --runtime=ascend -e ASCEND_VISIBLE_DEVICES=0 "$IMAGE" \
  python3 -c 'import torch, hyper_parallel; print(torch.arange(4, device="npu").sum().item())'
```

### 如何二次开发

在包含 `train.py` 的业务项目中，把应用的额外依赖写入 `pyproject.toml`，执行 `uv lock`。Python 次版本及框架版本要与所选镜像配套。将下面的内容保存为 `Dockerfile.hyper-parallel`。同步时会把业务依赖安装到镜像已有的环境，保留其中的 HyperParallel 和基座提供的框架。

```dockerfile
ARG HYPER_PARALLEL_IMAGE
FROM ${HYPER_PARALLEL_IMAGE}
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked --inexact --no-default-groups --no-install-project \
        --no-install-package torch --no-install-package torch-npu
COPY . .
CMD ["python3", "train.py"]
```

在宿主机项目目录构建。第一条 `docker run` 执行训练脚本，第二条打开子镜像的交互式 Bash。手动映射设备时，可在上面的 `runc` 命令中用 `hyper-parallel-training:local` 替换 `"$IMAGE"`。

```bash
docker build -f Dockerfile.hyper-parallel --build-arg HYPER_PARALLEL_IMAGE="$IMAGE" -t hyper-parallel-training:local .
docker run --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 hyper-parallel-training:local
docker run -it --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 hyper-parallel-training:local /bin/bash
```

修改 HyperParallel 自身时，在原生构建命令中将 `HYPER_PARALLEL_COMMIT` 和 `HYPER_PARALLEL_VERSION` 换为官方仓库可获取的源码提交和对应包版本，即可为目标 Python ABI 重新编译 wheel。

## 安全风险

- **容器用户。** 使用 `id` 核对容器内的运行用户。生产环境使用具备设备访问权限的非 root 用户。
- **主机资源。** 根据作业需求和主机容量，通过 `--cpus` 和 `--memory` 设置资源限制。
- **设备权限。** 只映射作业需要的设备，并以只读方式挂载宿主机驱动文件。Docker 默认授予映射设备读、写和 `mknod` 权限。`--privileged` 会扩大容器对宿主机的访问权限。

## 许可证与免责声明

HyperParallel 采用 Apache 2.0 许可证。拉取和使用镜像适用华为容器镜像许可协议。镜像内各组件适用各自的许可证。[Apache 2.0 许可证](https://github.com/mindspore-ai/hyper-parallel/blob/master/LICENSE) · [华为容器镜像许可协议](https://www.hiascend.com/legal/ascendhub-download)

[dockerfile]: https://github.com/mindspore-ai/hyper-parallel/blob/master/docker/Dockerfile
