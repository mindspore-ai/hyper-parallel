#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
NATIVE_ROOT="${PROJECT_ROOT}/build/native"
PAYLOAD_ROOT="${NATIVE_ROOT}/payload/hyper_parallel"
PAYLOAD_STAGING_ROOT="${NATIVE_ROOT}/payload-staging/full-build.$$"

function die() {
    echo "ERROR: $*" >&2
    exit 2
}

function prepare_pypi_wheel() {
    local wheel=$1 output=$2 staging="${WHEEL_OUTPUT_ROOT}/pypi"
    local name=${wheel##*/} target
    case "${name}" in
        *-linux_aarch64.whl) target=manylinux_2_34_aarch64 ;;
        *-linux_x86_64.whl) target=manylinux_2_34_x86_64 ;;
        *) die "Unsupported PyPI wheel platform: ${name}" ;;
    esac
    name="${name%-*}-${target}.whl"
    # Repair in the fresh wheel directory. Only expose the checked pair to the release job.
    auditwheel repair --plat "${target}" --only-plat --wheel-dir "${staging}" "${wheel}"
    auditwheel show "${staging}/${name}"
    twine check --strict "${staging}/${name}"
    (cd "${staging}" && sha256sum "${name}" > "${name}.sha256")
    mv "${staging}/${name}" "${staging}/${name}.sha256" "${output}/"
    echo "PyPI wheel: ${output}/${name}"
}

if [[ $# -eq 1 && ( "$1" == -h || "$1" == --help ) ]]; then
    echo "Usage: bash build.sh [--pypi | -h | --help]"
    echo "Build the indexed Dataset C++ helper and package HyperParallel."
    echo "  --pypi  Build a checked manylinux wheel and SHA-256 in build/pypi/ without uploading."
    exit 0
fi
PYPI_OUTPUT=""
if [[ $# -eq 1 && "$1" == --pypi ]]; then
    PYPI_OUTPUT="${PROJECT_ROOT}/build/pypi"
    # A failed build must not leave a previous candidate for wildcard collection.
    mkdir -p "${PYPI_OUTPUT}"
    rm -f "${PYPI_OUTPUT}"/hyper_parallel-*.whl "${PYPI_OUTPUT}"/hyper_parallel-*.whl.sha256
    for tool in auditwheel patchelf twine sha256sum; do
        command -v "${tool}" >/dev/null || die "Missing ${tool} on PATH for --pypi."
    done
elif [[ $# -ne 0 ]]; then
    die "Unknown option '$1'. Run bash build.sh --help."
fi
PYTHON_BIN=$(command -v python) || die "Python is unavailable in the active PATH."
UV_BIN=$(command -v uv) || die "Install uv and make it available on PATH to build the wheel."
cd "${PROJECT_ROOT}"
mkdir -p "${PAYLOAD_STAGING_ROOT}" "${NATIVE_ROOT}/logs"
trap 'rm -rf "${PAYLOAD_STAGING_ROOT}"' EXIT
bash hyper_parallel/data/offline/build.sh --stage-only 2>&1 | tee "${NATIVE_ROOT}/logs/offline.log"
cp -a "${NATIVE_ROOT}/components/offline/hyper_parallel/." "${PAYLOAD_STAGING_ROOT}/"

rm -rf "${PAYLOAD_ROOT}"
mkdir -p "$(dirname "${PAYLOAD_ROOT}")"
mv "${PAYLOAD_STAGING_ROOT}" "${PAYLOAD_ROOT}"
trap - EXIT
export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT="${PAYLOAD_ROOT}"
WHEEL_OUTPUT_ROOT="${NATIVE_ROOT}/wheel-output"
rm -rf "${WHEEL_OUTPUT_ROOT}"
mkdir -p "${WHEEL_OUTPUT_ROOT}"
"${UV_BIN}" build --wheel --python "${PYTHON_BIN}" --no-python-downloads --out-dir "${WHEEL_OUTPUT_ROOT}"
mapfile -t built_wheels < <(find "${WHEEL_OUTPUT_ROOT}" -maxdepth 1 -type f -name 'hyper_parallel-*.whl' -print)
[[ ${#built_wheels[@]} -eq 1 ]] || die "Expected one wheel under ${WHEEL_OUTPUT_ROOT}."
if [[ -n "${PYPI_OUTPUT}" ]]; then
    prepare_pypi_wheel "${built_wheels[0]}" "${PYPI_OUTPUT}"
    exit 0
fi
mkdir -p "${PROJECT_ROOT}/dist"
# CI archives dist with a wildcard; older versions must not enter the release.
rm -f "${PROJECT_ROOT}"/dist/hyper_parallel-*.whl "${PROJECT_ROOT}"/dist/hyper_parallel-*.whl.sha256
cp -a "${built_wheels[0]}" "${PROJECT_ROOT}/dist/"
echo "Build completed. PYTHONPATH payload: ${PAYLOAD_ROOT}"
echo "Wheel: ${PROJECT_ROOT}/dist/$(basename "${built_wheels[0]}")"
