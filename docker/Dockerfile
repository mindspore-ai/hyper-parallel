# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd.

# The build script selects AscendHub tags from the supported software stacks.
ARG ASCENDHUB=swr.cn-south-1.myhuaweicloud.com/ascendhub
ARG DEFAULT_PTA_TAG=2.9.0.post9-cann9.2.0-910b-ubuntu22.04-py3.12
ARG BASE_IMAGE=${ASCENDHUB}/torch-npu:${DEFAULT_PTA_TAG}
ARG DEFAULT_HYPER_PARALLEL_BRANCH=master
# Release tags and overviews refer to the same tested source revision.
ARG RELEASE_HYPER_PARALLEL_COMMIT=b723d8e67e914975b2633c7b95b64ed6ac822903
ARG RELEASE_HYPER_PARALLEL_VERSION=1.2.0.dev0
ARG HYPER_PARALLEL_VERSION
ARG HYPER_PARALLEL_COMMIT
ARG HYPER_PARALLEL_BRANCH
ARG PYTHON_VERSION
ARG CANN_VERSION
ARG TORCH_VERSION
ARG TORCH_NPU_VERSION

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM ${BASE_IMAGE} AS pta
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never
ARG PYTHON_VERSION
ARG CANN_VERSION
ARG TORCH_VERSION
ARG TORCH_NPU_VERSION
RUN actual=$(python3 -I -c 'import sys; print("%d.%d" % sys.version_info[:2])') \
    && case "$actual" in 3.10|3.11|3.12) ;; *) echo "Unsupported base Python: $actual" >&2; exit 1 ;; esac \
    && test "${PYTHON_VERSION:-$actual}" = "$actual" \
    && if [ -n "$CANN_VERSION" ]; then \
        test -d "/usr/local/Ascend/cann-$CANN_VERSION" || test -d "/usr/local/Ascend/ascend-toolkit/$CANN_VERSION" \
            || { echo "Base does not provide CANN $CANN_VERSION" >&2; exit 1; }; fi
COPY build.sh /tmp/hyper-parallel-build.sh
RUN UV_NO_CACHE=1 bash /tmp/hyper-parallel-build.sh _prepare_framework && rm /tmp/hyper-parallel-build.sh

FROM pta AS wheel
WORKDIR /build
RUN if ! command -v git >/dev/null || ! command -v g++ >/dev/null || ! command -v make >/dev/null; then \
        if command -v apt-get >/dev/null; then apt-get update && apt-get install -y --no-install-recommends git g++ make ca-certificates; \
        else dnf install -y git gcc-c++ make ca-certificates; fi; \
    fi
COPY build.sh /tmp/hyper-parallel-build.sh
ARG DEFAULT_HYPER_PARALLEL_BRANCH
ARG HYPER_PARALLEL_COMMIT
ARG HYPER_PARALLEL_BRANCH
RUN bash /tmp/hyper-parallel-build.sh _checkout-source \
    && bash /tmp/hyper-parallel-build.sh _build-wheel

FROM pta AS app
ARG HYPER_PARALLEL_VERSION
ARG HYPER_PARALLEL_COMMIT
COPY --from=wheel /build/dist/ /tmp/hyper-parallel-wheel/
COPY --from=wheel /tmp/hyper-parallel-revision /etc/hyper-parallel-revision
COPY build.sh /tmp/hyper-parallel-build.sh
RUN UV_NO_CACHE=1 bash /tmp/hyper-parallel-build.sh _install-runtime \
    && rm -r /tmp/hyper-parallel-wheel /tmp/hyper-parallel-build.sh
ENV VIRTUAL_ENV=/opt/hyper-parallel
ENV PATH=${VIRTUAL_ENV}/bin:${PATH}

LABEL org.opencontainers.image.title="HyperParallel" \
      org.opencontainers.image.description="Distributed PyTorch workloads on Ascend" \
      org.opencontainers.image.version="${HYPER_PARALLEL_VERSION}" \
      org.opencontainers.image.revision="${HYPER_PARALLEL_COMMIT}" \
      org.opencontainers.image.source="https://github.com/mindspore-ai/hyper-parallel" \
      org.opencontainers.image.documentation="https://github.com/mindspore-ai/hyper-parallel/tree/master/docker"

# Print the notice once and let the inherited AscendHub entrypoint initialize the selected product.
RUN printf '%s\n' "HyperParallel $(python3 -I -c 'from importlib.metadata import version; print(version("hyper-parallel"))')" \
        'Container image Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.' \
        'This container image and its contents are governed by the Huawei Container License Agreement ("License").' \
        'By pulling and using the container, you accept the terms and conditions of this License.' \
        'A copy of this License is made available in this container at: https://www.hiascend.com/en/legal/ascendhub-download' \
        'Note: You agree and undertake that when using Huawei or third-party software in this image, you will comply with the license agreement of the corresponding Huawei or third-party software.' \
        > /etc/hyper-parallel-image \
    && printf '%s\n' 'unset BASH_ENV' 'cat /etc/hyper-parallel-image >&2' > /etc/hyper-parallel-startup.sh
ENV BASH_ENV=/etc/hyper-parallel-startup.sh
WORKDIR /workspace
CMD ["/bin/bash"]
