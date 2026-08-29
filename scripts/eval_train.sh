#!/bin/bash
# Solve MATH-TRAIN at several generation lengths (a length sweep), greedy, to build
# probe training data. Each (problem, length) -> is_correct, so min-sufficient length
# = smallest length that solves. Train split is DISJOINT from MATH500 (a test subset),
# so no leakage into the Table-1 benchmark.
#
# NOTE: solve.py lives in the dllm_probe repo (the parent of DAEDAL), NOT in DAEDAL.
# Set PROBE_ROOT to that repo's path; this script cd's there before running.
set -e

# ---- resolve paths relative to THIS script (no machine-specific base paths) ----
# This script lives at <PROBE_ROOT>/DAEDAL/scripts/solve_math_train_sweep.sh, so:
#   SCRIPT_DIR  = .../DAEDAL/scripts
#   DAEDAL_ROOT = .../DAEDAL   (holds ckpts/, like the relative eval script)
#   PROBE_ROOT  = .../         (parent of DAEDAL; holds solve.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DAEDAL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- config (override any of these via env: PROBE_ROOT=... MODEL_PATH=... ./script.sh) ----
PROBE_ROOT="${PROBE_ROOT:-$(cd "${DAEDAL_ROOT}/.." && pwd)}"              # repo that contains solve.py
MODEL_PATH="${MODEL_PATH:-${DAEDAL_ROOT}/ckpts/LLaDA-8B-Instruct}"        # local ckpt (no re-download)
OUT_DIR="${OUT_DIR:-${PROBE_ROOT}/outputs/math_train_sweep}"
N_PER_LEVEL="${N_PER_LEVEL:-20}"          # ~20 per (subject,level) => ~700 balanced problems
LENGTHS=(64 128 256 512)             # skip 32 (rarely solves) & 2048 (too slow); adjust as needed
NGPU="${NGPU:-2}"                          # data-parallel shards, one per GPU

if [ ! -f "${PROBE_ROOT}/solve.py" ]; then
    echo "ERROR: ${PROBE_ROOT}/solve.py not found. Set PROBE_ROOT to the dllm_probe repo." >&2
    exit 1
fi
cd "$PROBE_ROOT"
mkdir -p "$OUT_DIR"
 
for L in "${LENGTHS[@]}"; do
    echo "==================================================================="
    echo "MATH-train sweep -> gen_length=${L}, steps=${L}"
    echo "==================================================================="
    # One shard per GPU, run concurrently, then wait for the length to finish.
    for ((s=0; s<NGPU; s++)); do
        OUT="${OUT_DIR}/solve.math_train.len${L}.shard${s}of${NGPU}.jsonl"
        CUDA_VISIBLE_DEVICES=$s python solve.py \
            --backend llada \
            --dataset math \
            --split train \
            --model "$MODEL_PATH" \
            --n-per-level "$N_PER_LEVEL" \
            --k 1 \
            --temperature 0.0 \
            --gen-length "$L" \
            --steps "$L" \
            --block-length 32 \
            --remasking low_confidence \
            --num-shards "$NGPU" \
            --shard-id "$s" \
            --out "$OUT" &
    done
    wait
    echo "  -> length ${L} done."
done

echo "All lengths done. Per-(problem,length) rows are in ${OUT_DIR}/"
