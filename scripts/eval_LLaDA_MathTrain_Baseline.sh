#!/bin/bash
# Baseline fixed-length SWEEP on MATH-train (balanced 20 per subject x level), like
# eval_LLaDA_Baseline.sh but on the `math_train` task -> probe training data.
# Each (problem, length) -> is_correct; smallest solving length = min-sufficient label.
# Run from the DAEDAL repo root (uses relative paths, same as eval_LLaDA_Baseline.sh).
#
# WHY THIS CHANGED
# This used to run `--model LLaDA`, whose generate() unmasks a FIXED count per step (top-k with
# k = steps/num_blocks; with steps=gen_length that is exactly 1 token per forward pass).
# Stage-1 and ProbeLen run `--model LLaDA_DAEDAL`, whose generate() unmasks EVERY position above
# high_conf_threshold (>=1, unbounded, with a top-1 fallback) and can exit early on a stagnant
# step. Two different decoders that merely share the word "canvas" -- and since the labels this
# script produces are the probe's TRAINING TARGET, a min-sufficient length measured under the
# old decoder does not transfer to the decoder the probe is later evaluated with.
#
# HOW THE CANVAS IS PINNED (gen_kwargs only -- no model code is touched)
#   eos_confidence_threshold=0.0        Stage-1 never expands:  (conf < 0.0)  is always False
#   expand_eos_confidence_threshold=0.0 Stage-2 never inserts:  (conf >= 0.0) is always True
#   max_gen_length=2048                 matches ProbeLen, so the +eos_check_tokens/2 (=16) that
#                                       LLaDA_DAEDAL.generate adds is NOT clamped -- the effective
#                                       canvas is ${length}+16, exactly as in ProbeLen/Baseline.
#
# alloc_out_csv writes the canvas generate() actually used, per problem, to
# ${OUTPUT_PATH}/stage1_alloc.rank*.csv -- every row should read exactly ${length}, which is a
# direct check that the two thresholds above really did pin it.
#
# The output dir is deliberately NOT ./results/math_train_baseline: metrics/math500.py globs
# *.jsonl, so writing beside the old LLaDA runs would average two decoders into one number.
set -e

BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH:-./results/math_train_baseline_daedal}"
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 10000) ))}"
TASK="math_train"
LENGTHS=(${LENGTHS:-1024})     # override via env, e.g. LENGTHS="32 64 128 256 512"

# LIMIT caps the number of docs -- for smoke-testing the multi-rank path cheaply before
# committing hours to the full 3262. Unset = all docs.
LIMIT_ARG=()
if [ -n "${LIMIT:-}" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

for length in "${LENGTHS[@]}"; do
    echo "======================================================"
    echo "<<Baseline · math_train / DAEDAL decoder>> -> canvas=${length} (+16 eos window)"
    echo "start: $(date -Is)"
    echo "======================================================"
    OUTPUT_PATH="${BASE_OUTPUT_PATH}/${TASK}_${length}"

    accelerate launch --config_file accelerate_config.yaml \
        --main_process_port "${MAIN_PROCESS_PORT}" evaluation_script.py \
        -m dllm_eval \
        --model LLaDA_DAEDAL \
        --tasks "${TASK}" \
        --batch_size 2 \
        --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> ,alloc_out_csv=${OUTPUT_PATH}/stage1_alloc.csv" \
        --gen_kwargs "block_length=32,initial_gen_length=${length},max_gen_length=2048,cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_confidence_threshold=0.0,expand_eos_confidence_threshold=0.0,expansion_factor=8,eos_check_tokens=32 " \
        --num_fewshot 0 \
        --output_path "${OUTPUT_PATH}" \
        --log_samples \
        --apply_chat_template \
        --fewshot_as_multiturn \
        "${LIMIT_ARG[@]}"

    python metrics/math500.py \
        --model_path "${MODEL_PATH}" \
        --res_path "${OUTPUT_PATH}"
    echo "done canvas ${length}: $(date -Is)"
done

echo "Done. Per-length results in ${BASE_OUTPUT_PATH}/; per-problem grades in each */per_problem_tokens.csv"
