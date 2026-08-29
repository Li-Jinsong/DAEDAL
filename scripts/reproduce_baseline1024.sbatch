#!/bin/bash
#SBATCH --job-name=base1024
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=5:00:00
#SBATCH --output=logs/base1024-%j.out
set -e

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal

export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1     # ignore ~/.local/lib/python3.13 site-packages
hash -r                        # forget any cached command paths

# NCCL settings -- the combination that finally made the 2-rank path reliable (jobs 1509238 and
# 1509239 both COMPLETED on watgpu508, the node that had wedged four times).
#   * the old NCCL_BLOCKING_WAIT=1 + NCCL_ASYNC_ERROR_HANDLING=0 pair was tuned for torch 2.0.1
#     and on 2.11 only makes a deadlock SILENT (nothing left to time out)
#   * RAS binds a fixed 127.0.0.1:28028, which collides on a shared node
#   * P2P/SHM off pushes NCCL onto plain sockets
#   * DEBUG must be INFO for DEBUG_SUBSYS to emit anything
# The real culprit was a fixed rendezvous port; every eval script now derives one per job.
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

# MATH-500 uniform baseline at canvas 1024 -- a sixth rung on the existing 32/64/128/256/512
# ladder in results/baseline_daedal/. Needed as the token-matched control for Stage-1 @1024,
# which spends 595-817 avg tokens: the existing top rung (512 -> 528 tokens) is well below that,
# so comparing Stage-1@1024 against it would credit the policy for a budget it never had.
#
# max_gen_length is 2048 in the script, so 1024+16 is NOT clamped (unlike Stage-1 at its
# ceiling) -- the effective canvas is a clean 1040 tokens.
#
# 500 problems, one generation each. The c512 rung took ~20 min of the 67 min full sweep, and
# cost grows with canvas, so budget 1-2h.
LENGTHS="1024" bash scripts/eval_LLaDA_Baseline.sh

echo "end=$(date -Is)"
