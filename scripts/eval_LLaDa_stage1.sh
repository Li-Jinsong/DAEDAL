#!/bin/bash
# DAEDAL Stage-1 ONLY: the pre-denoising length search, with Stage-2 expansion disabled
# (expand_eos_confidence_threshold=0.0). One canvas is chosen before generation and never grows --
# the same decision the probe makes, so this is the most directly comparable DAEDAL baseline.
#
# Matches eval_LLaDA_DAEDAL.sh: capped at 512 to match the probe's ladder, and sweeps only the
# Stage-1 threshold. Every Stage-2 param is left at its default.
set -e

# MAX_GEN_LENGTH is the Stage-1 ceiling, and it is baked into BASE_OUTPUT_PATH's default
# because a different ceiling is a different experiment: at the cap the +eos_check_tokens/2
# window gets clamped, so two ceilings are not comparable and must not share a directory
# (metrics/math500.py globs *.jsonl and would average them into one number).
#   MAX_GEN_LENGTH=1024 bash scripts/eval_LLaDa_stage1.sh
MAX_GEN_LENGTH="${MAX_GEN_LENGTH:-512}"             # 512 matches the probe's canvas ladder
BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH:-./results/stage1_only-${MAX_GEN_LENGTH}}"
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"

# Rendezvous port. This script was the ONLY eval script not overriding it, so it fell back to
# the hardcoded main_process_port: 20658 in accelerate_config.yaml -- the same fixed port for
# every Stage-1 job. Two of them on one node (or anyone else holding 20658) collide at
# rendezvous and wedge during bring-up, which is exactly the hang seen in 1509134 / 1509223.
# Derived from the job id, matching eval_LLaDA_{ProbeLen,Baseline,MathTrain_Baseline}.sh.
# Below 32768 to stay clear of the ephemeral range.
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 10000) ))}"

TASKS=("math500")
LENGTHS=(${LENGTHS:-64})
EOS_THRESHOLDS=(${EOS_THRESHOLDS:-0.9 0.7 0.5})     # Stage-1 length search; Stage-2 disabled
for task in "${TASKS[@]}"; do
    for length in "${LENGTHS[@]}"; do
      for thr in "${EOS_THRESHOLDS[@]}"; do
        echo "<<Stage1-only>> -> Task: ${task}, L_init: ${length}, L_max: ${MAX_GEN_LENGTH}, eos_thr: ${thr}"
        # thr MUST be in the path: metrics/math500.py globs *.jsonl and would otherwise
        # average all three thresholds into one number.
        OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}_max${MAX_GEN_LENGTH}_eos${thr}"

        accelerate launch --config_file "${ACCEL_CONFIG:-accelerate_config.yaml}" \
            --main_process_port "${MAIN_PROCESS_PORT}" evaluation_script.py \
            -m dllm_eval \
            --model LLaDA_DAEDAL \
            --tasks "${task}" \
            --batch_size 2 \
            --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> ,alloc_out_csv=${OUTPUT_PATH}/stage1_alloc.csv" \
            --gen_kwargs "block_length=32,initial_gen_length=${length},max_gen_length=${MAX_GEN_LENGTH},cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_confidence_threshold=${thr},expand_eos_confidence_threshold=0.0,expansion_factor=8,eos_check_tokens=32 " \
            --num_fewshot 0 \
            --output_path "${OUTPUT_PATH}" \
            --log_samples --apply_chat_template --fewshot_as_multiturn

        python metrics/${task}.py --model_path "${MODEL_PATH}" --res_path "${OUTPUT_PATH}"
      done
    done
done
