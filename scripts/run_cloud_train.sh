#!/usr/bin/env bash
# Runpod / クラウド GPU マシン向け 大規模 Expert Iteration 起動スクリプト（途中再開対応）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/src"

ITERATIONS="${ITERATIONS:-20}"
RUNS_PER_ITER="${RUNS_PER_ITER:-240}"
WORKERS="${WORKERS:-$(nproc)}"
ARENA_RUNS="${ARENA_RUNS:-16}"
CURRICULUM="${CURRICULUM:-progressive}"

echo "=== Spire Oracle クラウド大規模学習を開始 ==="
echo "Iterations=${ITERATIONS}, Runs/Iter=${RUNS_PER_ITER}, Workers=${WORKERS}, Curriculum=${CURRICULUM}"

python3 scripts/run_expert_iteration.py \
  --iterations "${ITERATIONS}" \
  --runs-per-iter "${RUNS_PER_ITER}" \
  --workers "${WORKERS}" \
  --arena-runs "${ARENA_RUNS}" \
  --curriculum "${CURRICULUM}" \
  --no-gpu-guard \
  --resume
