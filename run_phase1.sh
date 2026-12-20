#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    env_dir="$VIRTUAL_ENV"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    env_dir="$CONDA_PREFIX"
else
    echo "Activate the gram environment before running this script." >&2
    exit 1
fi

if [[ -x "$env_dir/bin/python" ]]; then
    python_bin="$env_dir/bin/python"
elif [[ -x "$env_dir/bin/python3" ]]; then
    python_bin="$env_dir/bin/python3"
else
    echo "Python executable not found in active environment: $env_dir" >&2
    exit 1
fi

echo "Using Python: $python_bin"
"$python_bin" -c 'import sys, torch; print(sys.executable); print("CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
"$python_bin" extract.py --output outputs/smoke --samples 8 --batch-size 8
"$python_bin" analysis.py --output outputs/smoke --bootstrap 0 --shuffle 0
"$python_bin" analysis.py --output outputs/smoke --split validation --bootstrap 0 --shuffle 0
"$python_bin" extract.py --output outputs/phase1 --batch-size 8
"$python_bin" analysis.py --output outputs/phase1 --split exploration
"$python_bin" analysis.py --output outputs/phase1 --split validation
