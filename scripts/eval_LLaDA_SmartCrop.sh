#!/bin/bash
# SmartCrop (arXiv:2603.06123) instead of DAEDAL's Stage-1 length search.
#
#   phi_i       = Pr(token_i = EoS)                       one forward pass, full masked canvas
#   Pr(L*<=l)   = 1 - prod_{j<=l} (1 - phi_j)             cumulative, NOT per-token
#   L_hat       = min{ l : Pr(L*<=l) >= tau }             then crop and denoise
#
# The comparable baseline for a one-shot allocator: Stage-1 needs ~45 forward passes to grow
# 64 -> ~600, SmartCrop needs 1 (but over the FULL canvas, so per-pass cost is higher).
# Stage-2 mask insertion is disabled inside the model, so the cropped canvas is what is denoised.
set -e

BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH:-./results/smartcrop-1024}"   # <- separate output dir
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"

# Rendezvous port, derived per job. Without this the run falls back to the hardcoded
# main_process_port: 20658 in accelerate_config.yaml -- the same fixed port for every job, which
# collides on a shared node and wedges during NCCL bring-up. That was the root cause of the long
# run of Stage-1 hangs (1509134 / 1509223). Below 32768 to stay clear of the ephemeral range.
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 10000) ))}"

TASKS=("math500")
MAX_GEN_LENGTH=1024                  # canvas the EoS logits are read from, and the crop ceiling
# the paper's sweep; 0.9 is its default. Override via env, e.g. TAUS="0.95 0.7"
TAUS=(${TAUS:-0.5 0.7 0.9 0.95 0.99})

for task in "${TASKS[@]}"; do
  for tau in "${TAUS[@]}"; do
    echo "<<SmartCrop>> -> Task: ${task}, L_max: ${MAX_GEN_LENGTH}, tau: ${tau}"
    # tau MUST be in the path: metrics/math500.py globs *.jsonl and would otherwise
    # average every threshold into one number.
    OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_max${MAX_GEN_LENGTH}_tau${tau}"

    accelerate launch --config_file "${ACCEL_CONFIG:-accelerate_config.yaml}" \
        --main_process_port "${MAIN_PROCESS_PORT}" evaluation_script.py \
        -m dllm_eval \
        --model LLaDA_SmartCrop \
        --tasks "${task}" \
        --batch_size 1 \
        --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> ,tau=${tau},crop_canvas=${MAX_GEN_LENGTH},alloc_out=${OUTPUT_PATH}/smartcrop_alloc" \
        --gen_kwargs "block_length=32,max_gen_length=${MAX_GEN_LENGTH},cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_check_tokens=32 " \
        --num_fewshot 0 \
        --output_path "${OUTPUT_PATH}" \
        --log_samples \
        --apply_chat_template \
        --fewshot_as_multiturn

    python metrics/math500.py --model_path "${MODEL_PATH}" --res_path "${OUTPUT_PATH}"
  done
done

echo
echo "allocations written to ${BASE_OUTPUT_PATH}/*/smartcrop_alloc.rank*.csv"
echo "  (doc_id,prompt_len,alloc_length -- same schema as stage1_alloc.rank*.csv)"
