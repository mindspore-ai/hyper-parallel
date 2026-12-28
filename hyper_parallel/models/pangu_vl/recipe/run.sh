#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
exec python -m hyper_parallel.models.pangu_vl.recipe.smoke
