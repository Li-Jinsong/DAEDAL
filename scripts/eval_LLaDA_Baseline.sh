#!/bin/bash
# UNIFORM (fixed-canvas) baseline, decoded by the SAME function as Stage-1 and ProbeLen.
#
# WHY THIS CHANGED
# This used to run `--model LLaDA`, whose generate() unmasks a FIXED count per step (top-k with
# k = steps/num_blocks; with steps=gen_length that is exactly 1 token per forward pass).
# Stage-1 and ProbeLen run `--model LLaDA_DAEDAL`, whose generate() unmasks EVERY position above
# high_conf_threshold (>=1, unbounded, with a top-1 fallback) and can exit early on a stagnant
# step. Two different decoders that merely share the word "canvas": at canvas 32, on the same 34
# problems, at temperature 0, they produced 0/34 identical outputs (100% vs 47% solved). Any
# "policy vs uniform" delta measured against the old baseline mixed allocation with decoder.
#
# HOW THE CANVAS IS PINNED (gen_kwargs only -- no model code is touched)
#   eos_confidence_threshold=0.0        Stage-1 never expands:  (conf < 0.0)  is always False
#   expand_eos_confidence_threshold=0.0 Stage-2 never inserts:  (conf >= 0.0) is always True
#   max_gen_length=2048                 matches ProbeLen, so the +eos_check_tokens/2 (=16) that
#                                       LLaDA_DAEDAL.generate adds is NOT clamped -- the effective
#                                       canvas is ${length}+16 here exactly as it is in ProbeLen.
# Everything else (block_length, cfg_scale, both conf thresholds, eos_check_tokens) already
# matched the Stage-1 / ProbeLen runs.
#
# alloc_out_csv writes the canvas generate() actually used, per problem, to
# ${OUTPUT_PATH}/stage1_alloc.rank*.csv -- every row should read exactly ${length}, which is a
# direct check that the two thresholds above really did pin it.
#
# The output dir is deliberately NOT ./results/baseline: metrics/math500.py globs *.jsonl, so
# writing beside the old LLaDA runs would average two decoders into one number.
set -e

BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH:-./results/baseline_daedal}"
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 10000) ))}"

TASKS=(${TASKS:-math500})                      # math500 | math_train; override via env
LENGTHS=(${LENGTHS:-32 64 128 256 512})        # the probe ladder; override via env

for task in "${TASKS[@]}"; do
    for length in "${LENGTHS[@]}"; do
        echo "======================================================"
        echo "<<Uniform / DAEDAL decoder>> -> Task: ${task}, canvas: ${length} (+16 eos window)"
        echo "start: $(date -Is)"
        echo "======================================================"
        OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}"

        accelerate launch --config_file accelerate_config.yaml \
            --main_process_port "${MAIN_PROCESS_PORT}" evaluation_script.py \
            -m dllm_eval \
            --model LLaDA_DAEDAL \
            --tasks "${task}" \
            --batch_size 2 \
            --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> ,alloc_out_csv=${OUTPUT_PATH}/stage1_alloc.csv" \
            --gen_kwargs "block_length=32,initial_gen_length=${length},max_gen_length=2048,cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_confidence_threshold=0.0,expand_eos_confidence_threshold=0.0,expansion_factor=8,eos_check_tokens=32 " \
            --num_fewshot 0 \
            --output_path "${OUTPUT_PATH}" \
            --log_samples \
            --apply_chat_template \
            --fewshot_as_multiturn

        python metrics/${task}.py \
            --model_path "${MODEL_PATH}" \
            --res_path "${OUTPUT_PATH}"
        echo "done canvas ${length}: $(date -Is)"
    done
done
