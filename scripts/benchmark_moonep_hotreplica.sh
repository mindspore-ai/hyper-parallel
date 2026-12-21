#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run on one free Ascend 950 node with CANN and the A5 HyperMulticore payload built.
set -eo pipefail
hp=$(cd "$(dirname "$0")/.." && pwd)
mc=${HYPER_MULTICORE_ROOT:-"$hp/../hyper-multicore"}
out=${1:?Supply an empty result directory on local storage}
mkdir -p "$out"
out=$(cd "$out" && pwd)
source "$mc/build/native/payload/hyper_multicore/lib/set_env.bash"
export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT="$out/native"
routing=distributed/expert_parallel/moonep/routing
mkdir -p "$out/native/$routing"
g++ -O3 -std=c++17 -shared -fPIC "$hp/hyper_parallel/$routing/csrc/host_ep8.cpp" \
    -o "$out/native/$routing/libhp_moonep_host.so"
export PYTHONPATH="$mc:$hp:${PYTHONPATH:-}"
export HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte_udma HYPER_MULTICORE_SHMEM_UDMA_QP_NUM=8
for method in moon hot; do
    torchrun --standalone --nproc-per-node=8 "$hp/scripts/benchmark_moonep_hotreplica.py" \
        "$method" --output "$out" 2>&1 | tee "$out/$method.log"
done
