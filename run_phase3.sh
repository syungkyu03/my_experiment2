#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    python_bin="$VIRTUAL_ENV/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
else
    python_bin="$(command -v python || command -v python3)"
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Python unavailable: $python_bin" >&2
    exit 1
fi

echo "Using Python: $python_bin"
"$python_bin" -c 'import torch, pandas, scipy, sklearn, matplotlib, PIL; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$python_bin" phase3.py "$@"
