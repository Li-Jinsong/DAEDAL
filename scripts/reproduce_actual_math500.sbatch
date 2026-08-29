#!/bin/bash
#SBATCH --job-name=actual-m500
#SBATCH --gres=gpu:2
#SBATCH --constraint=H200
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/actual-m500-%j.out
set -e

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal

export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1     # ignore ~/.local/lib/python3.13 site-packages
hash -r                        # forget any cached command paths

# NCCL settings that made the 2-rank path reliable. The actual culprit behind the long run of
# bring-up hangs was a FIXED rendezvous port -- eval_LLaDa_stage1.sh was the one script not
# overriding accelerate_config.yaml's main_process_port: 20658, so two jobs collided. Every eval
# script now derives a port per job. The rest below are belt-and-braces:
#   * the old NCCL_BLOCKING_WAIT=1 + NCCL_ASYNC_ERROR_HANDLING=0 pair was tuned for torch 2.0.1
#     and on 2.11 only makes a deadlock SILENT (nothing left to time out)
#   * RAS binds a fixed 127.0.0.1:28028, which collides on a shared node
#   * P2P/SHM off pushes NCCL onto plain sockets
#   * DEBUG must be INFO for DEBUG_SUBSYS to emit anything
unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_FR_BUFFER_SIZE=2000
export NCCL_RAS_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH

which python
which accelerate

# ProbeLen on MATH-500, driven by the ACTUAL generation lengths measured in the canvas-1024
# uniform run (results/baseline_daedal/math500_1024 -> effective_tokens per problem), and by
# those lengths x1.25, both capped at 1024.
#
# This is the oracle-ish reference: "how many tokens did this problem actually use". Only 2 of
# 500 problems saturated the 1024 canvas, so the measured lengths are real answer lengths and
# not truncations. Mean spend is 526 (actual) / 622 (x1.25) -- below every Stage-1@1024
# threshold (595-817), so matching their accuracy would be a strict win on cost.
#
# TASK defaults to math500, which is what these doc_ids key on -- no override needed.
# Output nests under results/probelen/actual_len/ alongside the math_train pair; each CSV gets
# its own directory because metrics/math500.py globs *.jsonl and would otherwise average runs.
for csv in results/alloc_actual_math500_1024.csv \
           results/alloc_actual_math500_1024_x1.25.csv; do
    name="$(basename "$csv" .csv)"
    name="${name#alloc_actual_}"                   # -> math500_1024 | math500_1024_x1.25
    echo "======================================================"
    echo "<<ProbeLen · actual lengths>> -> ${name}   ($(date -Is))"
    echo "  alloc_csv = ${csv}"
    echo "======================================================"
    ALLOC_CSV="./${csv}" \
    BASE_OUTPUT_PATH="./results/probelen/actual_len/${name}" \
        bash scripts/eval_LLaDA_ProbeLen.sh
done

echo "end=$(date -Is)"
