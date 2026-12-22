#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export A3_CASE=${1:?choose nf, mega, moon or hot}
case "$A3_CASE" in nf|mega|moon|hot) ;; *) exit 2 ;; esac
hp=${HP_ROOT:-"$here/../.."}
mc=${MC_ROOT:-"$here/../../../hyper-multicore"}
hp=$(cd "$hp" && pwd)
if [[ "$A3_CASE" != nf ]]; then
    mc=$(cd "$mc" && pwd)
    source "$mc/build/native/payload/hyper_multicore/lib/set_env.bash"
    export PYTHONPATH="$mc:${PYTHONPATH:-}" HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte
    unset HYPER_MULTICORE_SHMEM_UDMA_QP_NUM
fi
export PYTHONPATH="$hp:${PYTHONPATH:-}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT=${HYPER_PARALLEL_NATIVE_OUTPUT_ROOT:-"$hp/build/native/payload/hyper_parallel"}
export MOONEP_PROFILE_STEP=${MOONEP_PROFILE_STEP:--1} MOONEP_PROFILE_MICRO=${MOONEP_PROFILE_MICRO:-2}
export MOONEP_INTERNAL=${MOONEP_INTERNAL:-1}
root=${OUT_ROOT:-"$here/results"}
mkdir -p "$root"
export MOONEP_RESULT_DIR=$(mktemp -d "$(cd "$root" && pwd)/$A3_CASE.XXXXXXXX")
echo "$MOONEP_RESULT_DIR"
cd "$hp"
config="$here/$A3_CASE.yaml"
if [[ "$A3_CASE" == moon ]]; then config="$hp/training_config_moonep_8p_a3_bf16.yaml"; fi
python "$here/prepare.py" "$config" "$MOONEP_RESULT_DIR/config.yaml"
[[ "${CHECK_ONLY:-0}" == 1 ]] && exit 0
npu-smi info > "$MOONEP_RESULT_DIR/npu.txt"
git rev-parse HEAD > "$MOONEP_RESULT_DIR/hp.sha"
if [[ "$A3_CASE" != nf ]]; then git -C "$mc" rev-parse HEAD > "$MOONEP_RESULT_DIR/mc.sha"; fi
torchrun --standalone --nproc-per-node=8 "$here/launch.py" "$MOONEP_RESULT_DIR/config.yaml" 2>&1 | tee "$MOONEP_RESULT_DIR/train.log"
