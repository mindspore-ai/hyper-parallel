# HyperParallel on Atlas

> English | Simplified Chinese (`docker/OVERVIEW.zh.md`)

## Quick Reference

| Resource | Where to find it |
| --- | --- |
| Project and maintainers | [HyperParallel repository](https://github.com/mindspore-ai/hyper-parallel) · [Code owners](https://github.com/mindspore-ai/hyper-parallel/blob/master/CODEOWNERS) |
| Getting started | Run `bash docker/build.sh -t 910b` from the repository root to build upstream `master` locally. |
| Build recipe and CLI | [Dockerfile][dockerfile] · [build.sh](https://github.com/mindspore-ai/hyper-parallel/blob/master/docker/build.sh) |
| Upstream images | [Image registry](https://www.hiascend.com/en-sg/developer/ascendhub) · [TorchNPU images](https://www.hiascend.com/en-sg/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) · [CANN images](https://www.hiascend.com/en-sg/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884) |
| Documentation and community | [HyperParallel documentation](https://github.com/mindspore-ai/hyper-parallel/blob/master/README.md) · [CANN documentation](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/index/index.html) · [Atlas developer community](https://www.hiascend.com/en-sg/) |
| Report a problem | [HyperParallel issue tracker](https://github.com/mindspore-ai/hyper-parallel/issues) |

## HyperParallel

Use HyperParallel to run distributed PyTorch workloads on Atlas. The image adds the HyperParallel wheel, its Indexed Dataset extension and runtime dependencies to a TorchNPU (PTA) base. It starts from an official PTA image when one is available for the selected stack. Other supported Python versions use a CANN image and matching PyTorch and TorchNPU wheels.

## Supported Tags and Dockerfile Links

The tag catalog lists the current build targets for each supported CANN release. The tags are local build names for the source commit recorded in the recipe. To get the image name for the latest `master` or a selected commit, run `bash docker/build.sh --tags -t 910b -o ubuntu22.04` with the desired build options. [Supported Tags][supported-tags]

### Tag Naming Rules

`v{HyperParallel}-cann{CANN}-torch_npu{PTA}-{chip}-{OS}-py{Python}-{arch}-g{revision}`

| Field | Examples | Description |
| --- | --- | --- |
| HyperParallel | `v1.2.0.dev0` | HyperParallel wheel version |
| CANN | `cann9.2.0`, `cann9.1.0` | CANN toolkit version |
| PTA | `torch_npu2.9.0.post9` | TorchNPU package version |
| Chip | `910b`, `a3`, `950` | Atlas A2, Atlas A3 or 950PR/DT |
| OS | `ubuntu22.04`, `openeuler24.03` | Base operating system release |
| Python | `py3.10`, `py3.11`, `py3.12` | Python major and minor version |
| CPU architecture | `arm64`, `amd64` | Linux platform, with one tag per architecture |
| Source revision | `g0123456789ab` | First 12 characters of the commit used to build the wheel |

<!-- BEGIN generated image tags -->

### Default Stack Tags for CANN 9.2.0

| Tag | Dockerfile | Image contents |
| --- | --- | --- |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-910b-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-a3-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-ubuntu22.04-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-ubuntu22.04-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-openeuler24.03-py3.12-arm64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |
| `v1.2.0.dev0-cann9.2.0-torch_npu2.9.0.post9-950-openeuler24.03-py3.12-amd64-gb723d8e67e91` | [Dockerfile][dockerfile] | Official PTA base and HyperParallel |

[supported-tags]: https://github.com/mindspore-ai/hyper-parallel/blob/9bf8235ca2c5f9a8410dc418e8786875865e45d3/docker/supported_tags.md

<!-- END generated image tags -->

### Supported Software Stacks

<!-- BEGIN generated support matrix -->

| CANN | PyTorch | torch_npu (PTA) | Python | OS | Chips |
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

The script defaults to CANN 9.2.0, Python 3.12 and PTA 2.9.0.post9. [HyperParallel dependency lockfile](https://github.com/mindspore-ai/hyper-parallel/blob/master/uv.lock)

[hyper-parallel-training]: https://github.com/mindspore-ai/hyper-parallel/blob/master/examples/training_demo/README.md

<!-- END generated support matrix -->

For CANN 9.2.0 and 9.1.0, Python 3.12 uses the official PTA image. For Python 3.10 and 3.11, the recipe installs PyTorch CPU and TorchNPU wheels in the matching CANN image. The wheel build uses the base interpreter. [TorchNPU version compatibility](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

## Quick Start

### Prerequisites

- **Build host.** Use Linux with Bash 4+, GNU coreutils, Git and Docker. A CPU host can build the image with the interpreter in the base image. Cross-builds need a builder with emulation for the target architecture. Documentation generation, checks and publication also use awk and GNU diffutils.
- **Atlas runtime host.** Install the host NPU driver and firmware compatible with the CANN version in the image. For automatic device mapping, configure Docker with the `ascend` runtime. [Driver and firmware installation](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/softwareinst/instg/instg_0005.html) · [Version compatibility](https://www.hiascend.com/en-sg/developer/download/compatibility)

### Build Locally

Run the commands from the parent directory of `docker/`.

`bash docker/build.sh -t 910b` resolves upstream `master` once and uses the same full commit for both OS images.

<!-- BEGIN generated build example -->

```bash
bash docker/build.sh -t 910b -o ubuntu22.04
```

<!-- END generated build example -->

After the build succeeds, copy the full `IMAGE=hyper-parallel:…` line from its output and run it in your shell. The run and development examples use `"$IMAGE"` to refer to that local image.

| Script option | Values and defaults |
| --- | --- |
| `-t`, `--npu-type` (also `-c`, `--chip`) | Required for builds. Use `a2` or `910b` for A2, `a3` for A3, and `a5` or `950` for 950PR/DT. |
| `-o`, `--os` | `ubuntu22.04` or `openeuler24.03`. Omit to build both. |
| `-a`, `--arch` | Defaults to the host. `arm64`/`aarch64` or `amd64`/`x86_64`. |
| `--python-version` | Python 3.10, 3.11 or 3.12. Defaults to 3.12, the version in the published PTA image. |
| `--hyper-parallel-branch NAME` or `--hyper-parallel-commit SHA` | Select an official HyperParallel branch or a full 40-character commit. The default branch is `master`. The script resolves it once per invocation. |
| `--hyper-parallel-version V` | Expected wheel version. Defaults to the version in the selected commit's `setup.py`. |
| `--cann-version` | 9.2.0 (default) or 9.1.0. When only a PTA version is specified, the script selects its CANN release. CANN 9.1.0 defaults to PyTorch 2.9.0 and PTA 2.9.0.post8. |
| `--torch-version` | Select a PyTorch release for the chosen CANN version. The script resolves the matching PTA package. |
| `--pta-version`, `--torch-npu-version` | Aliases for the exact PTA package version. If you also select PyTorch, the two versions must match. |
| `--tags`, `--print-command` | Print image names or ready-to-run `docker build` commands with the base tag and full source commit. |
| `--no-cache`, `--network MODE` | Disable the Docker build cache or select the build network (for example, `host`). |
| `--push` | Build both OS images from the pinned release source before pushing them to Quay. Requires write access. Omit `--os`. |
| `--docs`, `--check`, `--export DIR` | Generate or check both overviews and the tag catalog. Use `--export DIR` to export the recipe, catalog and per-image overviews for the pinned source commit. |
| `-h`, `--help` | Print CLI help. |

To build for 910B with Ubuntu, Python 3.10 and PyTorch 2.10.0, run the following command.

```bash
bash docker/build.sh -t 910b -o ubuntu22.04 --python-version 3.10 --torch-version 2.10.0
```

To build the CANN 9.1.0 image for Atlas A2 with openEuler and the default framework stack, run this command.

```bash
bash docker/build.sh -t 910b -o openeuler24.03 --cann-version 9.1.0
```

The script composes `torch-npu:{PTA}-cann{CANN}-{chip}-{OS}-py{Python}` for published PTA images and `cann:{CANN}-{chip}-{OS}-py{Python}` when it assembles the PTA base. Docker selects the CPU architecture with `--platform`.

For native Docker builds, pass the image as `BASE_IMAGE`, optionally with `@sha256:<digest>` to pin it. The `pta` stage provides the framework stack for the wheel and runtime stages. To build a reusable PTA base, take the command from `--print-command`, add `--target pta` and set its output tag. Native Docker 18.09 builds can omit `--platform`.

Select a source with `HYPER_PARALLEL_COMMIT` or `HYPER_PARALLEL_BRANCH`. A direct build defaults to `master`. Use `--no-cache` to refresh the branch, or pass a full commit to reuse the cache. `HYPER_PARALLEL_VERSION` can validate the wheel version. Every image records the full commit in `/etc/hyper-parallel-revision`.

To build the default 910B / Ubuntu image with Docker directly, choose a local name and use it in the run commands below.

```bash
docker build --no-cache -f docker/Dockerfile -t hyper-parallel:dev docker/
IMAGE=hyper-parallel:dev
```

#### Software and Network Access

| Stage | Dependencies | Outbound access |
| --- | --- | --- |
| Pull the base (Docker daemon) | Public PTA or CANN image for the selected stack | HTTPS 443 to `swr.cn-south-1.myhuaweicloud.com` and its layer redirects under `*.obs.cn-south-1.myhuaweicloud.com` |
| Get uv (Docker daemon) | The `uv` binary from Astral's multi-architecture image, pinned to 0.13.10 | HTTPS 443 to `ghcr.io` and its layer redirects on `*.githubusercontent.com`. |
| Assemble a PTA base | CPU PyTorch and TorchNPU wheels for the CANN image's Python and CPU architecture | HTTPS 443 to `download.pytorch.org` and `download-r2.pytorch.org` for PyTorch, and the PyPI sites below for TorchNPU. |
| Fetch source and build the wheel | Git on the host to resolve a branch. Git, a C++ compiler, Make, setuptools, wheel and pybind11 in the build stage. | HTTPS 443 to `github.com` for branch resolution and source checkout. The official `gitcode.com` mirror can supply the same full commit. |
| Install Python packages | uv reads the selected commit's `uv.lock`, installs runtime packages in `/opt/hyper-parallel`, and checks their dependencies. Python inherits PyTorch and TorchNPU from the PTA base. | HTTPS 443 to `pypi.org` and `files.pythonhosted.org`. |
| Install missing OS tools (conditional) | Distribution-signed Ubuntu or openEuler packages | Ubuntu uses `ports.ubuntu.com` (arm64) or `archive.ubuntu.com` and `security.ubuntu.com` (amd64), typically HTTP 80. openEuler uses `repo.openeuler.org`, `repo.openeuler.openatom.cn`, `mirrors.openeuler.org` and mirrors returned by its metalink, over HTTPS 443. |
| Run on an NPU host | Matching Atlas hardware and a compatible driver. Use the `ascend` runtime for automatic device injection or standard `runc` for manual mapping. | A local image can run the single-device example offline. Multi-host training needs connectivity between the participating hosts. |

For separate build and NPU hosts, transfer the image with `docker save -o hyper-parallel.tar "$IMAGE"` and `docker load -i hyper-parallel.tar`. Configure the Docker daemon's proxy for registry pulls if needed. For downloads inside a build, configure Docker client proxy settings or pass `--build-arg HTTPS_PROXY` and `--build-arg HTTP_PROXY` to `docker build`.

The build uses `uv sync --frozen --only-group build` for the native extension and exports runtime versions and hashes from the same lockfile. The final image includes Pillow for model registration. For commits that predate the lockfile, uv resolves dependencies from the built wheel. Install additional operators for the model you plan to run. [Training recipes][hyper-parallel-training]

### Run a Container

The entrypoint prints the HyperParallel version and container license. To inspect the image on a CPU host, open Bash and run `python3 -I -c 'from importlib.metadata import version; print(*(version(p) for p in ("hyper-parallel", "torch", "torch-npu")))'`. Type `exit` to leave the container.

```bash
docker run -it --rm --runtime=runc "$IMAGE" /bin/bash
```

To check the installed package and native extension without a network or NPU, run this on the host. The CPU sum should be `6`.

```bash
docker run --rm --network=none --runtime=runc -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$IMAGE" \
  python3 -I -c 'import torch, hyper_parallel; from hyper_parallel.data.offline import _indexed_helpers_cpp; print(torch.arange(4).sum().item())'
```

On an Atlas host using the `ascend` runtime, choose a physical device available to the new container. Check load with `npu-smi info` and check container assignments when the device is exclusive. From your project directory, start a named container on device 1 and mount your code at `/workspace`.

```bash
docker run -it --rm --name hyper-parallel-dev --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 -v "$PWD:/workspace" -w /workspace "$IMAGE" bash
```

Leave the first terminal open. From a second host terminal, open another shell in the same container. Docker removes the container when the first shell exits.

```bash
docker exec -it hyper-parallel-dev bash
```

Inside the container, list the device and check a tensor operation. In this single-device example, `npu:0` is the device index inside the container and Python prints `1 6`.

```bash
npu-smi info -l
python3 -c 'import torch, hyper_parallel; print(torch.npu.device_count(), torch.arange(4, device="npu:0").sum().item())'
```

If `npu-smi` reports `-8020` (device in use), check whether another container holds the device exclusively. Choose an available device on the host and restart the container with its ID.

#### Map an NPU manually with runc

You can also use the standard `runc` runtime. This example uses an A2/910B host, physical device `/dev/davinci1` and a driver installed at `/usr/local/Ascend/driver`. Adjust the nodes and paths to match your host. Run the same device check inside.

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

| Optional flag | When to use it |
| --- | --- |
| `-v /data/my-dataset:/data:ro` | Replace the source path with your dataset directory. The project mount at `/workspace` is writable. |
| `--network host`, `--ipc=host` | Share the host network or IPC namespace when a distributed job requires it. |
| `--privileged` | On a host that permits privileged containers, this grants access to all host devices. Add `-e ASCEND_RT_VISIBLE_DEVICES=1` to select physical device 1 for PyTorch. `npu-smi` can still list all devices. |

To run an offline check from the host, this example uses physical device 0 and prints `6`.

```bash
docker run --rm --network=none --runtime=ascend -e ASCEND_VISIBLE_DEVICES=0 "$IMAGE" \
  python3 -c 'import torch, hyper_parallel; print(torch.arange(4, device="npu").sum().item())'
```

### Develop with a Derived Image

In the application containing `train.py`, declare its additional dependencies in `pyproject.toml` and run `uv lock`. Use the image's Python minor version and matching framework versions. Save the following as `Dockerfile.hyper-parallel`. The sync adds the application's locked dependencies to the image environment and preserves HyperParallel and the framework provided by the base.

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

Build from the project directory on the host. The first `docker run` executes the training script. The second opens an interactive shell. For manual device mapping, substitute `hyper-parallel-training:local` for `"$IMAGE"` in the `runc` example above.

```bash
docker build -f Dockerfile.hyper-parallel --build-arg HYPER_PARALLEL_IMAGE="$IMAGE" -t hyper-parallel-training:local .
docker run --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 hyper-parallel-training:local
docker run -it --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=1 hyper-parallel-training:local /bin/bash
```

To modify HyperParallel itself, set `HYPER_PARALLEL_COMMIT` and `HYPER_PARALLEL_VERSION` in the native build command to your public project commit and its package version, then rebuild the wheel for the selected Python ABI.

## Security Risks

- **Container user.** Check the runtime user with `id`. For production workloads, use a non-root user with permission to access the mapped devices.
- **Host resources.** Set `--cpus` and `--memory` according to the workload and the host's capacity.
- **Device permissions.** Map the devices needed by the job and mount host driver files read-only. Docker device mapping includes read, write and `mknod` permissions by default. `--privileged` grants broad access to the host.

## License and Disclaimer

HyperParallel uses the Apache 2.0 license. Pulling and using the image is subject to the Huawei Container License Agreement. Each bundled component retains its own license. [Apache 2.0 license](https://github.com/mindspore-ai/hyper-parallel/blob/master/LICENSE) · [Huawei Container License Agreement](https://www.hiascend.com/en-sg/legal/ascendhub-download)

[dockerfile]: https://github.com/mindspore-ai/hyper-parallel/blob/master/docker/Dockerfile
