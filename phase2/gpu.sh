#!/usr/bin/env bash
# Run from tmux. Pass the physical ID of one free card.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! ${1:-} =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash phase2/gpu.sh GPU_ID [--h | --efg [--remaining] | --suite | als lightgcn ...]' >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$1"
shift
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
if (( $# == 0 )); then set -- als lightgcn; fi
experiment=(--models "$@")
checks=()
if [[ "$1" == --suite ]]; then
    experiment=(--suite --learn)
    checks=(--suite)
fi
cache=data/processed/phase2
out="$cache/runs/$(date -u +%Y%m%dT%H%M%SZ)"
if [[ "$1" == --efg ]]; then
    out="$cache/efg/$(date -u +%Y%m%dT%H%M%SZ)"
elif [[ "$1" == --h ]]; then
    out="$cache/h/$(date -u +%Y%m%dT%H%M%SZ)"
fi
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "Results in $out"
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise SystemExit("Expected one visible GPU. Check nvidia-smi and your CUDA PyTorch environment.")
print(torch.__version__, torch.cuda.get_device_name(), "free GiB",torch.cuda.mem_get_info()[0]/2**30)
PY
if [[ "$1" == --h ]]; then
    python phase2/check_h.py --device cuda > "$out/check.log" 2>&1 || { tail -40 "$out/check.log"; exit 1; }
else
    python phase2/check.py --device cuda "${checks[@]}" > "$out/check.log" 2>&1 || { tail -40 "$out/check.log"; exit 1; }
fi
tail -1 "$out/check.log"
if [[ ! -f "$cache/validation.npz" ]]; then
    python phase2/prepare.py --raw "${RAW_DIR:-$HOME/aml-esp/data/raw}"
fi
meta="${META_FILE:-}"
raw="${RAW_DIR:-$HOME/aml-esp/data/raw}"
name=meta_Electronics.jsonl
if [[ -z "$meta" ]]; then
    for file in "$raw/raw/meta_categories/$name" "$raw/meta_categories/$name" "$raw/$name" "$cache/$name"; do
        if [[ -s "$file" ]]; then meta="$file"; break; fi
    done
fi
if [[ "$1" == --suite || "$1" == --efg || "$1" == --h ]]; then
    if [[ -z "$meta" ]]; then
        meta="$cache/$name"
        curl -fL --retry 3 -o "$meta.part" \
            "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/$name"
        mv "$meta.part" "$meta"
    fi
    [[ -s "$meta" ]] || { echo "Missing metadata $meta"; exit 1; }
    sha256sum "$meta" > "$out/metadata.sha256"
fi
if [[ "$1" == --h ]]; then
    python phase2/experiment_h.py --device cuda --meta "$meta" --out "$out"
elif [[ "$1" == --efg ]]; then
    shift
    python phase2/check_efg.py --device cuda
    python phase2/efg.py --device cuda --meta "$meta" --out "$out" "$@"
    python phase2/report_efg.py "$out" | tee "$out/summary.txt"
else
    python phase2/run.py --device cuda --users "${USERS_COUNT:-5000}" "${experiment[@]}" --out "$out" \
        --meta "$meta"
    python phase2/summary.py "$out" | tee "$out/summary.txt"
fi
echo "Completed $out"
