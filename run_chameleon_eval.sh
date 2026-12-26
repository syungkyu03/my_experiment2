#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    python_bin="$VIRTUAL_ENV/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
elif [[ -x ../.venv/bin/python ]]; then
    python_bin=../.venv/bin/python
else
    python_bin="$(command -v python || command -v python3)"
fi
if [[ ! -x "$python_bin" ]]; then
    printf 'Python unavailable at %s\n' "$python_bin" >&2
    exit 1
fi
entrypoint=chameleon_eval.py
if [[ "${1:-}" == --size-match ]]; then
    entrypoint=chameleon_size_match.py
    shift
fi
exec "$python_bin" "$entrypoint" "$@"
