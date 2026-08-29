#!/bin/bash
#SBATCH --job-name=stage1-1024
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/stage1-1024-%j.out
set -e

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal

export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1     # ignore ~/.local/lib/python3.13 site-packages
hash -r                        # forget any cached command paths

# NCCL / collective-hang settings -- see reproduce.sbatch for the full history. Short version:
# NCCL_BLOCKING_WAIT=1 + NCCL_ASYNC_ERROR_HANDLING=0 (tuned for torch 2.0.1) make a deadlock
# SILENT on torch 2.11: blocking wait parks the main thread and the disabled watchdog leaves
# nothing to time out. Jobs 1503341/1508539/1508554/1509049 each hung 8-10h without raising.
unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1   # watchdog aborts a wedged collective
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_FR_BUFFER_SIZE=2000           # flight recorder dumps the in-flight collective


# NCCL's RAS subsystem binds a FIXED address (127.0.0.1:28028). On a shared node any other
# NCCL job already holding it makes ours fail with
#     ras/client_support.cc:179 NCCL WARN Call to bind failed: Address already in use
# (seen on watgpu508, job 1509134). Per-job rendezvous ports do not help -- the RAS port is not
# derived from anything. RAS is diagnostics only, so switching it off is free.
export NCCL_RAS_ENABLE=0

# --- the bring-up hang, and what is left to try ---------------------------------------------
# Bring-up wedged 6 times (1503341, 1508539, 1508554, 1509049, 1509134, 1509223): both ranks at
# sm=99%/mem=0%, ~92W of 300W, no progress, no error. The watchdog NEVER fires -- even after
# 65 min against a 30 min PG timeout -- and it only watches collectives once the communicator
# exists, so execution never left ncclCommInitRank. Bootstrap, not a collective.
#
# Ruled out: node type (Ada and H200 both), rendezvous port collision, GPU P2P status (topo
# reports OK), other tenants on the GPUs, the NCCL RAS fixed-port collision, and pinning
# NCCL_SOCKET_IFNAME=lo (tried in 1509223 -- hung anyway).
#
# Every success so far (1507893, 1508255, and the 1-GPU 1509225) ran on watgpu908; every hang
# on watgpu208 or watgpu508, both heavily shared. That points at the two visible GPUs being an
# awkward pair on a busy node, which is exactly what disabling the P2P and shared-memory
# transports works around: NCCL falls back to plain sockets. Slower, but sockets cannot wedge
# the way a P2P mapping can.
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1

# INFO is required for DEBUG_SUBSYS to emit anything -- the previous attempt set the subsystem
# filter while leaving the level at WARN, so it logged 0 NCCL INFO lines and told us nothing.
# If this still hangs, the log now shows exactly how far bootstrap got.
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH

which python
which accelerate

# Stage-1 length search with a 1024 ceiling, swept over three EOS-confidence thresholds.
# Output: results/stage1_only-1024/math500_64_max1024_eos{0.9,0.7,0.5}/
# The ceiling is in the path because it changes the experiment -- at the cap the
# +eos_check_tokens/2 window is clamped, so 512- and 1024-ceiling runs are not comparable, and
# metrics/math500.py globs *.jsonl (a shared directory would average them into one number).
#
# The 512-ceiling run at eos0.3 took ~57 min. A 1024 ceiling means more Stage-1 expansion and
# more problems reaching the cap, so budget 1.5-3h per threshold, ~5-9h for all three.
MAX_GEN_LENGTH=1024 EOS_THRESHOLDS="0.9 0.7 0.5" bash scripts/eval_LLaDa_stage1.sh

echo "end=$(date -Is)"
