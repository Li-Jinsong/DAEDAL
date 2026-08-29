#!/bin/bash
# Capture step-0 hidden-state features for the MATH-train problems, at EVERY canvas in the
# baseline sweep -- the probe-side companion to eval_LLaDA_MathTrain_Baseline.sh.
#
# That script generates and grades (problem, canvas) -> is_correct. This one produces the FEATURES
# for the same (problem, canvas) pairs, joinable on doc_id: the capture script reads the task's own
# YAML and applies its process_docs, so it enumerates docs in exactly the harness's order.
#
# Cheap compared to the sweep: 3262 docs x 5 canvases is ~16k single forward passes, not
# generations. One GPU is plenty -- no accelerate, no data parallelism.
#
# capture_task_features.py lives in the DAEDAL repo root, but imports its feature helpers from the
# dllm_probe repo. That repo is found via DLLM_PROBE_ROOT, defaulting to the parent of DAEDAL --
# set it explicitly if DAEDAL was cloned standalone (e.g. ~/DAEDAL).
# Run from the DAEDAL repo root, like the eval scripts.
set -e

# ---- resolve paths relative to THIS script (no machine-specific base paths) ----
#   SCRIPT_DIR  = <DAEDAL_ROOT>/scripts
#   DAEDAL_ROOT = <DAEDAL_ROOT>   (holds ckpts/, dllm_eval/tasks/, capture_task_features.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DAEDAL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export DLLM_PROBE_ROOT="/u4/mbuleshn/new_project"
if [ ! -f "${DLLM_PROBE_ROOT}/dllm_probe/__init__.py" ]; then
    echo "ERROR: no dllm_probe/ under DLLM_PROBE_ROOT=${DLLM_PROBE_ROOT}" >&2
    echo "       point it at the directory that CONTAINS dllm_probe/" >&2
    exit 1
fi
# ---- config (override via env: MODEL_PATH=... CANVASES=... ./script.sh) ----
MODEL_PATH="${MODEL_PATH:-${DAEDAL_ROOT}/ckpts/LLaDA-8B-Instruct}"   # local ckpt (no re-download)
TASK="${TASK:-math_train}"
CANVASES="${CANVASES:-32,64,128,256,512}"        # MUST match the sweep's gen_length values
LAYERS="${LAYERS:-all}"                          # e.g. "0,1,2,4,8" to shrink the npz
POOLS="${POOLS:-hs_answer,hs_prompt_answer}"     # add hs_prompt for a third pool
OUT_DIR="${OUT_DIR:-${DAEDAL_ROOT}/results/features_${TASK}}"
SMOKE="${SMOKE:-0}"                              # SMOKE=1 -> 8 docs, one canvas, determinism check

CAPTURE="${DAEDAL_ROOT}/capture_task_features.py"
if [ ! -f "$CAPTURE" ]; then
    echo "ERROR: ${CAPTURE} not found." >&2
    exit 1
fi
cd "$DAEDAL_ROOT"

EXTRA=""
if [ "$SMOKE" != "0" ]; then
    CANVASES="64"
    OUT_DIR="${DAEDAL_ROOT}/results/features_${TASK}_smoke"
    EXTRA="--n 8 --repeats 2"
    echo "[smoke] 8 docs, canvas 64, determinism check -> ${OUT_DIR}"
fi

echo "======================================================"
echo "<<Capture · ${TASK}>> canvases=${CANVASES} layers=${LAYERS}"
echo "  model   = ${MODEL_PATH}"
echo "  out_dir = ${OUT_DIR}"
echo "======================================================"

mkdir -p "$OUT_DIR"

# The python script skips canvases whose npz already exists, so re-running resumes.
python capture_task_features.py \
    --daedal-dir "$DAEDAL_ROOT" \
    --task "$TASK" \
    --backend llada \
    --model "$MODEL_PATH" \
    --canvases "$CANVASES" \
    --layers "$LAYERS" \
    --pools "$POOLS" \
    --out-dir "$OUT_DIR" \
    $EXTRA

echo "Done. One features_${TASK}_c<canvas>.npz per canvas in ${OUT_DIR}/ (+ capture_meta.json)."
echo "Join to the sweep labels on doc_id; labels come from ${TASK}_<canvas>/ under results/."
