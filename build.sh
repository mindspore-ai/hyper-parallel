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

if [[ $# -eq 1 && ( "$1" == -h || "$1" == --help ) ]]; then
    echo "Usage: bash build.sh [--with-ascendc] [-h | --help]"
    echo "Build the indexed Dataset C++ helper and one wheel in dist/."
    echo "  --with-ascendc  Precompile Ascend C extensions with the active PyTorch and CANN toolkit."
    exit 0
fi
with_ascendc=false
if [[ $# -eq 1 && "$1" == --with-ascendc ]]; then
    with_ascendc=true
elif [[ $# -ne 0 ]]; then
    die "Unknown option '$1'. Run bash build.sh --help."
fi
PYTHON_BIN=$(command -v python) || die "Python is unavailable in the active PATH."
UV_BIN=$(command -v uv) || die "Install uv and make it available on PATH to build the wheel."
cd "${PROJECT_ROOT}"
mkdir -p dist
# CI collects dist/ with a wildcard, even after an interrupted build.
rm -f dist/hyper_parallel-*.whl dist/hyper_parallel-*.whl.sha256
# Keep local builds usable outside a clean checkout. Only pin release links to a known revision.
unset HYPER_PARALLEL_PYPI_COMMIT
if [[ -e .git ]] && git diff --quiet HEAD -- 2>/dev/null; then
    HYPER_PARALLEL_PYPI_COMMIT=$(git rev-parse --verify HEAD)
    export HYPER_PARALLEL_PYPI_COMMIT
fi
mkdir -p "${PAYLOAD_STAGING_ROOT}" "${NATIVE_ROOT}/logs"
trap 'rm -rf "${PAYLOAD_STAGING_ROOT}"' EXIT
bash hyper_parallel/data/offline/build.sh --stage-only 2>&1 | tee "${NATIVE_ROOT}/logs/offline.log"
cp -a "${NATIVE_ROOT}/components/offline/hyper_parallel/." "${PAYLOAD_STAGING_ROOT}/"
repair_args=()
if [[ "${with_ascendc}" == true ]]; then
    "${PYTHON_BIN}" -m hyper_parallel.ops.ascendc._build "${PAYLOAD_STAGING_ROOT}" \
        2>&1 | tee "${NATIVE_ROOT}/logs/ascendc.log"
    # The target environment supplies PyTorch, torch_npu and the CANN runtime.
    for lib in torch_cpu c10 torch_npu ascendcl runtime opapi_math error_manager profapi \
               unified_dlog mmpa ascend_dump c_sec; do
        repair_args+=(--exclude "lib${lib}.so")
    done
fi

rm -rf "${PAYLOAD_ROOT}"
mkdir -p "$(dirname "${PAYLOAD_ROOT}")"
mv "${PAYLOAD_STAGING_ROOT}" "${PAYLOAD_ROOT}"
trap - EXIT
export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT="${PAYLOAD_ROOT}"
WHEEL_OUTPUT_ROOT="${NATIVE_ROOT}/wheel-output"
rm -rf "${WHEEL_OUTPUT_ROOT}"
mkdir -p "${WHEEL_OUTPUT_ROOT}"
trap 'rm -rf "${WHEEL_OUTPUT_ROOT}"' EXIT
"${UV_BIN}" build --wheel --python "${PYTHON_BIN}" --no-python-downloads --out-dir "${WHEEL_OUTPUT_ROOT}"
mapfile -t built_wheels < <(find "${WHEEL_OUTPUT_ROOT}" -maxdepth 1 -type f -name 'hyper_parallel-*.whl' -print)
[[ ${#built_wheels[@]} -eq 1 ]] || die "Expected one wheel under ${WHEEL_OUTPUT_ROOT}."
wheel=${built_wheels[0]}
case "${wheel}" in
    *-linux_aarch64.whl|*-linux_x86_64.whl)
        # Keep the intermediate Linux wheel private until auditwheel validates the target ABI.
        arch=${wheel##*-linux_}
        arch=${arch%.whl}
        platform="manylinux_2_34_${arch}"
        # For a cross-build, auditwheel can only infer the target from the binary itself.
        target=${platform}
        [[ "${arch}" == "$(uname -m)" ]] || target=auto
        "${UV_BIN}" tool run --python "${PYTHON_BIN}" --no-python-downloads \
            --with patchelf==0.19.3.0 --from auditwheel==6.8.2 auditwheel repair \
            --plat "${target}" --only-plat "${repair_args[@]}" --wheel-dir "${WHEEL_OUTPUT_ROOT}/repaired" "${wheel}"
        name=${wheel##*/}
        wheel="${WHEEL_OUTPUT_ROOT}/repaired/${name%-*}-${platform}.whl"
        [[ -f "${wheel}" ]] || die "Expected a wheel for ${platform}. Check the build toolchain."
        ;;
esac
mv "${wheel}" dist/
echo "Build completed. PYTHONPATH payload: ${PAYLOAD_ROOT}"
echo "Wheel: ${PROJECT_ROOT}/dist/${wheel##*/}"
