#!/usr/bin/env bash
# Run from tmux. Pass the physical ID of one free card.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! ${1:-} =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash phase2/gpu.sh GPU_ID [als lightgcn ...]' >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$1"
shift
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
if (( $# == 0 )); then set -- als lightgcn; fi
cache=data/processed/phase2
out="$cache/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "Results in $out"
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise SystemExit("Expected one visible GPU. Check nvidia-smi and your CUDA PyTorch environment.")
print(torch.__version__, torch.cuda.get_device_name(), "free GiB",torch.cuda.mem_get_info()[0]/2**30)
PY
python phase2/check.py --device cuda > "$out/check.log" 2>&1 || { tail -40 "$out/check.log"; exit 1; }
tail -1 "$out/check.log"
if [[ ! -f "$cache/validation.npz" ]]; then
    python phase2/prepare.py --raw "${RAW_DIR:-$HOME/aml-esp/data/raw}"
fi
python phase2/run.py --device cuda --users "${USERS_COUNT:-5000}" --models "$@" --out "$out" \
    --meta "${META_FILE:-$HOME/aml-esp/data/raw/raw/meta_categories/meta_Electronics.jsonl}"
python phase2/summary.py "$out" | tee "$out/summary.txt"
echo "Completed $out"
