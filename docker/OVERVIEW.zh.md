# HyperParallel 昇腾镜像

在昇腾上使用 HyperParallel 运行分布式 PyTorch 训练。构建先准备 TorchNPU（PTA）基座，再安装 HyperParallel wheel、Indexed Dataset 扩展及运行依赖。已发布的组合使用官方 PTA 镜像，其余 Python 组合通过官方 CANN 镜像和配套框架 wheel 组装 PTA 基座。

## 快速参考

| 项目 | 入口 |
| --- | --- |
| 使用方式 | 在仓库根目录运行 `bash docker/build.sh -t 910b`，默认构建上游 `master`。 |
| 构建配方与脚本 | [Dockerfile](./Dockerfile) · [build.sh](./build.sh) |
| 上游镜像 | [AscendHub TorchNPU](https://www.hiascend.com/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) · [AscendHub CANN](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884) |

## 支持的构建组合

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
| 9.0.0 | 2.9.0 | 2.9.0.post2 | 3.11 | ubuntu22.04, openeuler24.03 | 910b, a3 |

脚本默认使用 Python 3.12 和 PTA 2.9.0.post9。 [HyperParallel 运行依赖](https://github.com/mindspore-ai/hyper-parallel/blob/master/requirements.txt)

[hyper-parallel-setup]: https://github.com/mindspore-ai/hyper-parallel/blob/master/setup.py
[hyper-parallel-training]: https://github.com/mindspore-ai/hyper-parallel/blob/master/examples/training_demo/deepseek_v41/deepseek_v41_quick_start.md

<!-- END generated support matrix -->

镜像按 CPU 架构分别构建和标记。`910b` 对应 Atlas A2，`950` 对应 950PR/DT。

CANN 9.2.0 的 Python 3.12 使用已发布的 PTA 镜像。Python 3.10 和 3.11 使用对应的 CANN 镜像，按 Python ABI 和 CPU 架构安装 PyTorch CPU 与 TorchNPU wheel。CANN 9.0.0 使用已发布的 Python 3.11 PTA 镜像。HyperParallel wheel 用基座自带的解释器编译。[HyperParallel 包元数据][hyper-parallel-setup]

### 镜像标签

`v{HyperParallel版本}-cann{CANN版本}-torch_npu{PTA版本}-{芯片}-{操作系统}-py{Python版本}-{CPU架构}-g{源码提交}`

各字段依次表示 HyperParallel 源码版本、CANN 工具包版本、TorchNPU 包版本、芯片、操作系统发行版、Python 主次版本、Linux CPU 架构，以及编译 HyperParallel **wheel 的源码提交号**前 12 位。全部标签共用一份 [Dockerfile](./Dockerfile)。

## 快速开始

### 在 Linux CPU 主机上构建

主机构建需要 Bash 4+、GNU coreutils、Git 和 Docker。文档生成、校验与双系统推送还需 awk 和 GNU diffutils（`cmp`、`diff`）。通常按目标 CPU 原生构建，跨架构时需先为构建器配置模拟。以下命令在 `docker/` 的上一级目录执行，构建时无需 NPU 或宿主机 Python。

`bash docker/build.sh -t 910b` 会解析一次上游 `master`，双系统使用同一完整提交。

<!-- BEGIN generated build example -->

```bash
bash docker/build.sh -t 910b -o ubuntu22.04
```

<!-- END generated build example -->

构建成功后，脚本会打印一行 `IMAGE=hyper-parallel:…`。将输出的完整一行复制到当前终端执行，后面的运行和二次开发命令就可以用 `"$IMAGE"` 引用刚构建的本地镜像。

| 脚本参数 | 取值与默认行为 |
| --- | --- |
| `-t`、`--npu-type`（也可用 `-c`、`--chip`） | 构建必填。A2 用 `a2` 或 `910b`，A3 用 `a3`，A5 用 `a5` 或 `950`。 |
| `-o`、`--os` | `ubuntu22.04` 或 `openeuler24.03`。省略时构建双系统。 |
| `-a`、`--arch` | 默认使用宿主机架构。支持 `arm64`/`aarch64`、`amd64`/`x86_64`。 |
| `--python-version` | CANN 9.2.0 支持 3.10、3.11、3.12，CANN 9.0.0 支持 3.11。默认采用已发布 PTA 镜像的 Python。 |
| `--hyper-parallel-branch NAME` 或 `--hyper-parallel-commit SHA` | 选择官方 HyperParallel 分支或完整的 40 位提交号。默认使用 `master`，脚本每次只解析一次分支。 |
| `--hyper-parallel-version V` | 指定预期的 wheel 版本，默认为所选提交的 `setup.py` 版本。 |
| `--cann-version` | 默认 `9.2.0`。只指定 PTA 版本时，脚本按 PTA 配套选择 CANN。9.0.0 覆盖 A2/A3，配套 Python 3.11、PyTorch 2.9.0 和 PTA 2.9.0.post2。 |
| `--torch-version` | 指定所选 CANN 行中的 PyTorch 版本，脚本自动匹配 PTA。 |
| `--pta-version`、`--torch-npu-version` | 同一参数的两种写法，均使用完整 PTA 包版本。同时指定 PyTorch 时两者须匹配。 |
| `--tags`、`--print-command` | 分别打印镜像名、可直接执行的 `docker build` 命令。命令包含基座标签和完整源码提交。 |
| `--no-cache`、`--network MODE` | 禁用 Docker 构建缓存，或设置构建期间的网络模式（例如 `host`）。 |
| `--push` | 使用配方固定源码构建双系统，均成功后推送到 Quay。需要写权限，请省略 `--os`。 |
| `--docs`、`--check`、`--export DIR` | 生成或检查仓库内的双语概述。`--export DIR` 为固定提交导出逐镜像的分发文档。 |
| `-h`、`--help` | 显示帮助。 |

例如，在 910B 上构建 Ubuntu、Python 3.10 和 PyTorch 2.10.0 的组合。

```bash
bash docker/build.sh -t 910b -o ubuntu22.04 --python-version 3.10 --torch-version 2.10.0
```

脚本按配套参数拼接已发布的 `torch-npu:{PTA}-cann{CANN}-{芯片}-{系统}-py{Python}`，或用于组装 PTA 的 `cann:{CANN}-{芯片}-{系统}-py{Python}`。CANN 9.0.0 沿用 `{PTA}-{芯片}-{系统}-py{Python}` 标签。Docker 按 `--platform` 选择 CPU 架构。

直接使用 `docker build` 时，可通过 `BASE_IMAGE` 传入基座引用，附加 `@sha256:<digest>` 可固定基座内容。`pta` 阶段为 wheel 构建和成品提供框架环境。若需单独构建可复用的 PTA 基座，使用 `--print-command` 打印的命令，添加 `--target pta` 并指定输出标签。Docker 18.09 原生构建可省略 `--platform`。

用 `HYPER_PARALLEL_COMMIT` 或 `HYPER_PARALLEL_BRANCH` 选择源码。原生构建默认使用 `master`，可用 `--no-cache` 刷新分支，或指定完整提交以复用缓存。可用 `HYPER_PARALLEL_VERSION` 校验 wheel 版本，成品在 `/etc/hyper-parallel-revision` 记录完整提交号。

直接用 Docker 构建默认的 910B / Ubuntu 镜像时，可自行命名并用该名称运行。

```bash
docker build --no-cache -f docker/Dockerfile -t hyper-parallel:dev docker/
IMAGE=hyper-parallel:dev
```

### 软件依赖与网络访问

| 阶段 | 软件或资源 | 需要访问的站点 |
| --- | --- | --- |
| 拉取基座（Docker 守护进程） | 与所选组合匹配的公开 AscendHub PTA 或 CANN 镜像 | HTTPS 443，`swr.cn-south-1.myhuaweicloud.com` 及镜像层重定向的 `*.obs.cn-south-1.myhuaweicloud.com` |
| 获取 uv（Docker 守护进程） | 从 Astral 官方多架构镜像提取 `uv`，固定为 0.13.10 | HTTPS 443，`ghcr.io` 及镜像层重定向的 `*.githubusercontent.com`。 |
| 组装 PTA 基座 | 与 CANN 镜像的 Python 和 CPU 架构对应的 PyTorch CPU 与 TorchNPU wheel | PyTorch 使用 `download.pytorch.org` 及 `download-r2.pytorch.org`，TorchNPU 使用下方的 PyPI 站点，均为 HTTPS 443。 |
| 获取源码、编译 wheel | 构建主机使用 Git 解析分支。构建阶段使用 Git、C++、Make、setuptools、wheel 和 pybind11。 | HTTPS 443，访问 `github.com` 解析分支并获取源码。已知完整提交时，可从 `gitcode.com` 官方镜像获取同一提交。 |
| 安装 Python 包 | uv 读取所选源码提交的 `uv.lock`，将运行依赖安装到 `/opt/hyper-parallel` 并校验依赖关系。Python 直接使用 PTA 基座的 PyTorch 和 TorchNPU。 | HTTPS 443，`pypi.org`、`files.pythonhosted.org`。 |
| 补装系统工具（按需） | 发行版签名的 Ubuntu 或 openEuler 软件包 | Ubuntu 通常通过 HTTP 80 访问 `ports.ubuntu.com`（arm64）或 `archive.ubuntu.com`、`security.ubuntu.com`（amd64）。openEuler 通过 HTTPS 443 访问 `repo.openeuler.org`、`repo.openeuler.openatom.cn`、`mirrors.openeuler.org` 及其 metalink 返回的软件源。 |
| 在 NPU 主机运行 | 配套的昇腾硬件和宿主机驱动。Ascend Docker Runtime 可自动挂载设备，标准 runc 可手动映射。 | 本地镜像可断网执行单卡示例。多机训练需配置参与主机间的通信。 |

构建机与设备机分开时，可用 `docker save -o hyper-parallel.tar "$IMAGE"` 导出，传输后用 `docker load -i hyper-parallel.tar` 导入。拉取镜像需要代理时，请为 Docker 守护进程配置代理。构建容器内的下载可使用 Docker 客户端代理配置，或在原生 `docker build` 命令中传入 `--build-arg HTTPS_PROXY`、`--build-arg HTTP_PROXY`。

构建阶段用 `uv sync --frozen --only-group build` 准备原生扩展编译工具，再从同一份锁文件导出运行依赖的版本和哈希。成品镜像包含模型注册所需的 Pillow。对于引入锁文件之前的提交，uv 从生成的 wheel 解析依赖。模型专用算子按对应训练样例另行准备。[DeepSeek V4.1 快速启动][hyper-parallel-training]

### 交互式启动与进入容器

容器启动时会显示 HyperParallel 版本和镜像许可。在 CPU 主机上可用下列命令进入 Bash，再运行 `python3 -I -c 'from importlib.metadata import version; print(*(version(p) for p in ("hyper-parallel", "torch", "torch-npu")))'` 查看三个软件包的版本。输入 `exit` 退出。

```bash
docker run -it --rm --runtime=runc "$IMAGE" /bin/bash
```

在有配套驱动和 Ascend Docker Runtime 的设备机上，先确认目标卡可分配给新容器。可用 `npu-smi info` 查看负载，使用独占设备时还需检查现有容器的设备分配。以下以物理卡 1 为例，从业务项目目录启动命名容器，并把当前源码挂到 `/workspace`。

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

### 二次开发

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

## 许可证与免责声明

HyperParallel 采用 [Apache 2.0 许可证](https://github.com/mindspore-ai/hyper-parallel/blob/master/LICENSE)。拉取和使用镜像适用[华为容器镜像许可协议](https://www.hiascend.com/legal/ascendhub-download)。镜像内各组件适用各自的许可证。
