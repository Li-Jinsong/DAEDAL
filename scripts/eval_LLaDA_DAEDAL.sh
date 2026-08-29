#!/bin/bash
set -e


BASE_OUTPUT_PATH="./results/daedal-512"
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"


TASKS=("math500")
LENGTHS=(64)
MAX_GEN_LENGTH=512                      # match the probe's canvas ladder (32..512)
EOS_THRESHOLDS=(0.9)            # Stage-1 length search only; Stage-2 params unchanged
for task in "${TASKS[@]}"; do
    for length in "${LENGTHS[@]}"; do
      for thr in "${EOS_THRESHOLDS[@]}"; do
        echo "======================================================"
        echo "<<DAEDAL>> -> Task: ${task}, L_init: ${length}, L_max: ${MAX_GEN_LENGTH}, eos_thr: ${thr}"
        echo "======================================================"
        # thr MUST be in the path: metrics/math500.py globs *.jsonl and would otherwise
        # average all three thresholds into one number.
        OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}_max${MAX_GEN_LENGTH}_eos${thr}"

        accelerate launch --config_file accelerate_config.yaml evaluation_script.py \
            -m dllm_eval \
            --model LLaDA_DAEDAL \
            --tasks "${task}" \
            --batch_size 8 \
            --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> " \
            --gen_kwargs "block_length=32,initial_gen_length=${length},max_gen_length=${MAX_GEN_LENGTH},cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_confidence_threshold=${thr},expand_eos_confidence_threshold=0.9,expansion_factor=8,eos_check_tokens=32 "  \
            --num_fewshot 0  \
            --output_path "${OUTPUT_PATH}" \
            --log_samples \
            --apply_chat_template \
            --fewshot_as_multiturn
        
        python metrics/${task}.py \
            --model_path "${MODEL_PATH}" \
            --res_path "${OUTPUT_PATH}"
      done
    done
done
