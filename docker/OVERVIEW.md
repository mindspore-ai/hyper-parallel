# HyperParallel on Ascend

Run distributed PyTorch workloads on Ascend with HyperParallel. The recipe adds the HyperParallel wheel, its Indexed Dataset extension and runtime dependencies to a TorchNPU (PTA) base. It uses published AscendHub PTA images when available and assembles a PTA base from an official CANN image and matching framework wheels for the other Python versions.

## Quick reference

| Resource | Where to find it |
| --- | --- |
| Getting started | Run `bash docker/build.sh -t 910b` from the repository root to build upstream `master` locally. |
| Build recipe and CLI | [Dockerfile](./Dockerfile) · [build.sh](./build.sh) |
| Upstream images | [AscendHub TorchNPU](https://www.hiascend.com/en/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) · [AscendHub CANN](https://www.hiascend.com/en/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884) |

## Supported build targets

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
| 9.0.0 | 2.9.0 | 2.9.0.post2 | 3.11 | ubuntu22.04, openeuler24.03 | 910b, a3 |

The script defaults to Python 3.12 and PTA 2.9.0.post9. [HyperParallel runtime requirements](https://github.com/mindspore-ai/hyper-parallel/blob/master/requirements.txt)

[hyper-parallel-setup]: https://github.com/mindspore-ai/hyper-parallel/blob/master/setup.py
[hyper-parallel-training]: https://github.com/mindspore-ai/hyper-parallel/blob/master/examples/training_demo/README.md

<!-- END generated support matrix -->

The recipe builds a separate tag for each CPU architecture. The chip tag `910b` denotes Atlas A2, and `950` covers 950PR/DT.

On CANN 9.2.0, Python 3.12 uses the published PTA image. For Python 3.10 and 3.11, the recipe uses the matching CANN image and installs the CPU PyTorch and TorchNPU wheels for its interpreter and CPU architecture. CANN 9.0.0 uses the published PTA image with Python 3.11. The HyperParallel wheel is built with the base interpreter. [HyperParallel package metadata][hyper-parallel-setup]

### Image tags

`v{HyperParallel}-cann{CANN}-torch_npu{PTA}-{chip}-{OS}-py{Python}-{arch}-g{revision}`

In order, the fields identify the HyperParallel source version, CANN toolkit, TorchNPU package, target chip, OS release, Python major/minor version, Linux CPU architecture and first 12 characters of the HyperParallel **wheel source** commit. All tags use the same [Dockerfile](./Dockerfile).

## Quick start

### Build on a Linux CPU host

Build on the target CPU architecture with Bash 4+, GNU coreutils, Git and Docker. Generating or checking the documentation and pushing an OS pair also require awk and GNU diffutils (`cmp` and `diff`). Cross-building requires a builder with emulation for that architecture. Run the following from the parent of `docker/`. Building the wheel requires no NPU or host Python.

`bash docker/build.sh -t 910b` resolves upstream `master` once and uses the same full commit for both OS images.

<!-- BEGIN generated build example -->

```bash
bash docker/build.sh -t 910b -o ubuntu22.04
```

<!-- END generated build example -->

After the build succeeds, copy the full `IMAGE=hyper-parallel:…` line from its output and run it in your shell. The run and development examples use `"$IMAGE"` to refer to that local image.

| Script option | Values and defaults |
| --- | --- |
| `-t`, `--npu-type` (also `-c`, `--chip`) | Required for builds. A2: `a2` or `910b`. A3: `a3`. A5: `a5` or `950`. |
| `-o`, `--os` | `ubuntu22.04` or `openeuler24.03`. Omit to build both. |
| `-a`, `--arch` | Defaults to the host. `arm64`/`aarch64` or `amd64`/`x86_64`. |
| `--python-version` | Python 3.10, 3.11 or 3.12 for CANN 9.2.0, and 3.11 for CANN 9.0.0. Defaults to the Python in the published PTA image. |
| `--hyper-parallel-branch NAME` or `--hyper-parallel-commit SHA` | Select an official HyperParallel branch or a full 40-character commit. The default branch is `master`. The script resolves it once per invocation. |
| `--hyper-parallel-version V` | Expected wheel version. Defaults to the version in the selected commit's `setup.py`. |
| `--cann-version` | Defaults to 9.2.0. When only a PTA version is specified, the script selects its CANN release. CANN 9.0.0 covers A2/A3 with Python 3.11, PyTorch 2.9.0 and PTA 2.9.0.post2. |
| `--torch-version` | Select a PyTorch release for the chosen CANN version. The script resolves the matching PTA package. |
| `--pta-version`, `--torch-npu-version` | Aliases for the exact PTA package version. If you also select PyTorch, the two versions must match. |
| `--tags`, `--print-command` | Print image names or ready-to-run `docker build` commands with the base tag and full source commit. |
| `--no-cache`, `--network MODE` | Disable the Docker build cache or select the build network (for example, `host`). |
| `--push` | Build both OS images from the pinned release source before pushing them to Quay. Requires write access. Omit `--os`. |
| `--docs`, `--check`, `--export DIR` | Generate or check the repository overviews. Use `--export DIR` to prepare per-image documentation for a fixed release commit. |
| `-h`, `--help` | Print CLI help. |

To build for 910B with Ubuntu, Python 3.10 and PyTorch 2.10.0, run the following command.

```bash
bash docker/build.sh -t 910b -o ubuntu22.04 --python-version 3.10 --torch-version 2.10.0
```

The script composes `torch-npu:{PTA}-cann{CANN}-{chip}-{OS}-py{Python}` for published PTA images and `cann:{CANN}-{chip}-{OS}-py{Python}` when it assembles the PTA base. CANN 9.0.0 uses the published legacy PTA tag `{PTA}-{chip}-{OS}-py{Python}`. Docker selects the CPU architecture with `--platform`.

For native Docker builds, pass the image as `BASE_IMAGE`, optionally with `@sha256:<digest>` to pin it. The `pta` stage provides the framework stack for the wheel and runtime stages. To build a reusable PTA base, take the command from `--print-command`, add `--target pta` and set its output tag. Native Docker 18.09 builds can omit `--platform`.

Select a source with `HYPER_PARALLEL_COMMIT` or `HYPER_PARALLEL_BRANCH`. A direct build defaults to `master`. Use `--no-cache` to refresh the branch, or pass a full commit to reuse the cache. `HYPER_PARALLEL_VERSION` can validate the wheel version. Every image records the full commit in `/etc/hyper-parallel-revision`.

To build the default 910B / Ubuntu image with Docker directly, choose a local name and use it in the run commands below.

```bash
docker build --no-cache -f docker/Dockerfile -t hyper-parallel:dev docker/
IMAGE=hyper-parallel:dev
```

### Software and network access

| Stage | Dependencies | Outbound access |
| --- | --- | --- |
| Pull the base (Docker daemon) | Public AscendHub PTA or CANN image for the selected stack | HTTPS 443 to `swr.cn-south-1.myhuaweicloud.com` and its layer redirects under `*.obs.cn-south-1.myhuaweicloud.com` |
| Get uv (Docker daemon) | The `uv` binary from Astral's multi-architecture image, pinned to 0.13.10 | HTTPS 443 to `ghcr.io` and its layer redirects on `*.githubusercontent.com`. |
| Assemble a PTA base | CPU PyTorch and TorchNPU wheels for the CANN image's Python and CPU architecture | HTTPS 443 to `download.pytorch.org` and `download-r2.pytorch.org` for PyTorch, and the PyPI sites below for TorchNPU. |
| Fetch source and build the wheel | Git on the host to resolve a branch. Git, a C++ compiler, Make, setuptools, wheel and pybind11 in the build stage. | HTTPS 443 to `github.com` for branch resolution and source checkout. The official `gitcode.com` mirror can supply the same full commit. |
| Install Python packages | uv reads the selected commit's `uv.lock`, installs runtime packages in `/opt/hyper-parallel`, and checks their dependencies. Python inherits PyTorch and TorchNPU from the PTA base. | HTTPS 443 to `pypi.org` and `files.pythonhosted.org`. |
| Install missing OS tools (conditional) | Distribution-signed Ubuntu or openEuler packages | Ubuntu uses `ports.ubuntu.com` (arm64) or `archive.ubuntu.com` and `security.ubuntu.com` (amd64), typically HTTP 80. openEuler uses `repo.openeuler.org`, `repo.openeuler.openatom.cn`, `mirrors.openeuler.org` and mirrors returned by its metalink, over HTTPS 443. |
| Run on an NPU host | Matching Ascend hardware and a compatible host driver. Use Ascend Docker Runtime for automatic device injection or standard runc for manual mapping. | The single-device example runs offline from a local image. Multi-host training needs connectivity between the participating hosts. |

For separate build and NPU hosts, transfer the image with `docker save -o hyper-parallel.tar "$IMAGE"` and `docker load -i hyper-parallel.tar`. Configure the Docker daemon's proxy for registry pulls if needed. For downloads inside a build, configure Docker client proxy settings or pass `--build-arg HTTPS_PROXY` and `--build-arg HTTP_PROXY` to `docker build`.

The build uses `uv sync --frozen --only-group build` for the native extension and exports runtime versions and hashes from the same lockfile. The final image includes Pillow for model registration. For commits that predate the lockfile, uv resolves dependencies from the built wheel. Install additional operators for the model you plan to run. [Training recipes][hyper-parallel-training]

### Start and enter an interactive container

The entrypoint prints the HyperParallel version and container license. To inspect the image on a CPU host, open Bash and run `python3 -I -c 'from importlib.metadata import version; print(*(version(p) for p in ("hyper-parallel", "torch", "torch-npu")))'`. Type `exit` to leave the container.

```bash
docker run -it --rm --runtime=runc "$IMAGE" /bin/bash
```

On a device host with a compatible driver and Ascend Docker Runtime, choose a physical device available to the new container. Check load with `npu-smi info` and check container assignments when the device is exclusive. From your project directory, start a named container on device 1 and mount your code at `/workspace`.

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

### Extend the image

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

## License and disclaimer

HyperParallel is licensed under [Apache 2.0](https://github.com/mindspore-ai/hyper-parallel/blob/master/LICENSE). Pulling and using the image is subject to the [Huawei Container License Agreement](https://www.hiascend.com/en/legal/ascendhub-download). Each bundled component retains its own license.
