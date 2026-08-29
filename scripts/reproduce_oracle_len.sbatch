#!/bin/bash
#SBATCH --job-name=oracle-len
#SBATCH --gres=gpu:2
#SBATCH --constraint=H200
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=logs/oracle-len-%j.out
set -e

# ORACLE canvas allocation on MATH500: give every problem exactly the canvas its own answer
# needed, taken from the uniform-1024 baseline's effective_tokens.
#
# This is the CEILING of any length-prediction method. If allocating the true realised length
# does not hold accuracy, no predictor of that length can either -- which is the thing to know
# before investing in a better predictor.
#
#   source : results/baseline_daedal/math500_1024/per_problem_tokens.csv  (effective_tokens)
#   policy : LLaDA_ProbeLen rounds each length UP to a whole block of 32 and denoises at exactly
#            that canvas -- eos_confidence_threshold=0 and expand_eos_confidence_threshold=0, so
#            no Stage-1 search and no Stage-2 expansion. The canvas is the prediction, nothing else.
#
# Reference points on the same 500 problems / same model:
#   uniform c1024 (the source run)   41.4%   1040 total   526 eff   50.6% ratio
#   DAEDAL Stage-1 eos0.5            38.8%    595 total   469 eff   78.7% ratio
#   DAEDAL Stage-1 eos0.7            40.6%    708 total   523 eff   73.9% ratio
#   DAEDAL Stage-1 eos0.9            39.6%    817 total   554 eff   67.8% ratio
#   oracle, projected                   ?     543 total   526 eff   96.8% ratio
#
# The projection assumes accuracy survives the smaller canvas; that is exactly the open question,
# because the trajectory sweep showed accuracy is NOT monotone in canvas.

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal
export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1
hash -r

# NCCL settings copied from reproduce_stage1.sbatch -- see its header for the full history of
# the bring-up hangs these avoid.
unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_FR_BUFFER_SIZE=2000
export NCCL_RAS_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1

mkdir -p logs

export ALLOC_CSV="./results/baseline_daedal/math500_1024/per_problem_tokens.csv"
export LEN_COL="effective_tokens"          # not in _LEN_CANDS, so name it explicitly
export DEFAULT_LEN=1024                    # any doc missing from the CSV falls back to baseline
export TASK=math500
export BASE_OUTPUT_PATH="./results/oracle_len-1024"

bash scripts/eval_LLaDA_ProbeLen.sh
