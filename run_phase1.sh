#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
python extract.py --output outputs/smoke --samples 8 --batch-size 8
python analysis.py --output outputs/smoke --bootstrap 0 --shuffle 0
python extract.py --output outputs/phase1 --batch-size 8
python analysis.py --output outputs/phase1 --split exploration
