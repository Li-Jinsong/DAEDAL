#!/bin/bash
#SBATCH --job-name=smartcrop
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/smartcrop-%j.out
set -e

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal

export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1     # ignore ~/.local/lib/python3.13 site-packages
hash -r                        # forget any cached command paths

# NCCL settings that made the 2-rank path reliable. The root cause of the long run of bring-up
# hangs was a FIXED rendezvous port: some eval scripts did not override accelerate_config.yaml's
# main_process_port: 20658, so two jobs on one node collided. Every eval script now derives a
# port per job (eval_LLaDA_SmartCrop.sh included). The rest below are belt-and-braces:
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

# SmartCrop (arXiv:2603.06123): a ONE-SHOT allocator. Reads Pr(token_i = EoS) from a single
# forward over the full masked canvas, takes L_hat = min{l : Pr(L*<=l) >= tau}, crops, denoises.
#
# Comparable to Stage-1 @1024 (results/stage1_only-1024/): same decoder, same block_length=32,
# high_conf=0.9, low_conf=0.1, cfg_scale=0.0, eos_check_tokens=32, same 1024 ceiling, Stage-2
# disabled in both. Allocation is the only intended difference.
#
# CAVEAT for that comparison: SmartCrop runs --batch_size 1 (canvases differ per problem, so it
# is structural, not a flag) while Stage-1 runs 2. tok_batch_encode left-pads and generate's
# internal mask only covers the tail, so at batch 2 the leading pad tokens are attended. Same
# asymmetry ProbeLen has. It is confined to prompt padding, not the denoiser, but the two are
# not guaranteed bit-identical even at temperature 0.
#
# Running 0.95 and 0.7 first -- they bracket the paper's 0.9 default, so they bound the
# accuracy/token trade-off before spending on the rest of the sweep. Drop TAUS to get all five
# (0.5 0.7 0.9 0.95 0.99).
#
# 2 taus x 500 problems at batch 1. Stage-1@1024 took ~90 min per threshold, so budget 3-4h.
# Output: results/smartcrop-1024/math500_max1024_tau{0.95,0.7}/
# Per-problem allocations land in smartcrop_alloc.rank*.csv (same schema as stage1_alloc).
TAUS="0.95 0.7" bash scripts/eval_LLaDA_SmartCrop.sh

echo "end=$(date -Is)"
