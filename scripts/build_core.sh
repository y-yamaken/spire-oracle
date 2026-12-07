#!/usr/bin/env bash
# Linux / Runpod GPU Pod 向け spire_core C++ 拡張ビルドスクリプト
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
JOBS="${1:-$(nproc)}"

if [ ! -d "${REPO_ROOT}/third_party/sts_lightspeed" ]; then
  echo "=== sts_lightspeed をクローンします ==="
  git clone https://github.com/gamerpuppy/sts_lightspeed.git "${REPO_ROOT}/third_party/sts_lightspeed"
  git -C "${REPO_ROOT}/third_party/sts_lightspeed" submodule update --init --depth 1 json
fi

PYTHON_EXE="${PYTHON_EXE:-$(which python3)}"
PYBIND_DIR="$("${PYTHON_EXE}" -m pybind11 --cmakedir)"

echo "=== 互換パッチ適用 ==="
"${PYTHON_EXE}" "${REPO_ROOT}/scripts/patch_sts_lightspeed.py"

echo "=== CMake Configure & Build (-j ${JOBS}) ==="
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="${PYTHON_EXE}" \
  -Dpybind11_DIR="${PYBIND_DIR}"

cmake --build "${BUILD_DIR}" --target spire_core -j "${JOBS}"
ls -lh "${REPO_ROOT}"/src/spire_ai/spire_core*.so
