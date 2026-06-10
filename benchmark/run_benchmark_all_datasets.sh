#!/usr/bin/env bash
set -euo pipefail

N=${1:-20}
PROFILE=${2:-core}
COMPARISON=${3:-public_cag_compare}
shift 3 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON="${REPO_ROOT}/venv/bin/python"
[[ -x "${PYTHON}" ]] || PYTHON="python3"

for dataset in hotpotqa 2wikimultihopqa musique; do
  "${PYTHON}" "${SCRIPT_DIR}/benchmark.py" public-qa \
    --dataset "${dataset}" \
    --n "${N}" \
    --profile "${COMPARISON}" \
    "$@"
done
