#!/bin/bash
# Evaluate MATH500 with a per-problem canvas length read from a CSV (keyed by doc_id ==
# canvas_experiment 'math-000NN' index), instead of DAEDAL's Stage-1. Denoises at exactly
# the given length (no expansion). Compare accuracy / avg length vs baseline sweep, DAEDAL,
# Stage-1-only, oracle.
#
# ALLOC_CSV: a CSV with an id column (doc_id/problem_id) and a length column
#            (length/canvas/pred/msc/min_solving_canvas/...). e.g. export from the notebook:
#              probe_choice_df.to_csv("alloc_probe.csv")   # columns: problem_id,length
#            or reuse canvas_labels_m500.csv (len_col=min_solving_canvas) for an ORACLE run.
# Run from the DAEDAL repo root.
set -e

BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH:-./results/probelen}"   # override via env; give each
                                                             # ALLOC_CSV its own dir, since
                                                             # metrics/math500.py globs *.jsonl
MODEL_PATH="./ckpts/LLaDA-8B-Instruct"
ALLOC_CSV="${ALLOC_CSV:-./alloc_probe.csv}"     # override via env
LEN_COL="${LEN_COL:-}"                           # optional: force the length column name
DEFAULT_LEN="${DEFAULT_LEN:-256}"

# Rendezvous port. Must be a real port (never 0 -- see accelerate_config.yaml). Derived
# from the job id so a job landing on a node another job is still draining from cannot
# collide. Below 32768 to stay clear of the ephemeral range.
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 10000) ))}"

# TASK is overridable: an ALLOC_CSV keyed by math_train doc_ids has to be evaluated on
# math_train, not math500 (3262 rows vs 500, and the doc_id spaces are unrelated).
# metrics/math500.py is the right grader for both -- eval_LLaDA_MathTrain_Baseline.sh uses it too.
TASK="${TASK:-math500}"
OUTPUT_PATH="${BASE_OUTPUT_PATH}/${TASK}"

LEN_ARG=""
if [ -n "$LEN_COL" ]; then LEN_ARG=",len_col=${LEN_COL}"; fi

accelerate launch --config_file accelerate_config.yaml \
    --main_process_port "${MAIN_PROCESS_PORT}" evaluation_script.py \
    -m dllm_eval \
    --model LLaDA_ProbeLen \
    --tasks "${TASK}" \
    --batch_size 1 \
    --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> ,alloc_csv=${ALLOC_CSV},default_length=${DEFAULT_LEN}${LEN_ARG}" \
    --gen_kwargs "block_length=32,max_gen_length=2048,cfg_scale=0.0,high_conf_threshold=0.9,low_conf_threshold=0.1,eos_check_tokens=32 " \
    --num_fewshot 0 \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    --apply_chat_template \
    --fewshot_as_multiturn

python metrics/math500.py --model_path "${MODEL_PATH}" --res_path "${OUTPUT_PATH}"
