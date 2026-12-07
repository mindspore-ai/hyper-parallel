#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

cd "$REPO_ROOT"
exec torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" \
    scripts/train_vl.py "$SCRIPT_DIR/qwen3_omni_single.yaml" "$@"
