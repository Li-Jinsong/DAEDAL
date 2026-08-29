#!/bin/bash
#SBATCH --job-name=traj-one
#SBATCH --gres=gpu:2
# The env is now torch 2.11.0+cu128, which ships sm_90 kernels, so H200 runs natively -- the
# old note here about torch 2.0.1+cu117 topping out at sm_86 no longer applies.
# Pinning H200 also avoids watgpu208: every multi-rank hang so far (1503341, 1508539) landed
# there and deadlocked in the first NCCL collective at ~90W with sm=99%/mem=0%, while the runs
# that completed (1507893, 1508255) were on watgpu908.
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --output=logs/traj-one-%j.out
set -e

cd /u4/mbuleshn/DAEDAL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u4/mbuleshn/DAEDAL/conda_envs/daedal

export PATH="/u4/mbuleshn/DAEDAL/conda_envs/daedal/bin:$PATH"
export PYTHONNOUSERSITE=1     # ignore ~/.local/lib/python3.13 site-packages
hash -r                        # forget any cached command paths

# NCCL / collective-hang settings.
#
# The previous settings here (NCCL_BLOCKING_WAIT=1 + NCCL_ASYNC_ERROR_HANDLING=0) were tuned
# for torch 2.0.1, whose watchdog could not abort a wedged collective. This env is torch
# 2.11.0, which logs both of those names as DEPRECATED in favour of TORCH_NCCL_*. Worse, the
# combination is exactly what makes a deadlock silent: blocking wait parks the main thread and
# the disabled watchdog leaves nothing to time out. Jobs 1503341 / 1508539 / 1508554 all hung
# at the FIRST collective (right after "Building contexts") and burned 8-10h each without ever
# raising -- 1508554 only ended because Slurm preempted it.
#
# Watchdog on, blocking wait off: a wedged collective now aborts with a traceback naming the
# op after the PG timeout, instead of hanging until the walltime runs out.
unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_FR_BUFFER_SIZE=2000           # flight recorder: dumps the in-flight collective
                                           # (TORCH_NCCL_TRACE_BUFFER_SIZE is deprecated in 2.11)

# NCCL's RAS subsystem binds a FIXED address (127.0.0.1:28028), so on a shared node it collides
# with any other NCCL job already holding it ("Call to bind failed: Address already in use",
# seen on watgpu508 in job 1509134). Per-job rendezvous ports do not help -- the RAS port is not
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
# awkward pair on a busy node, which is what disabling the P2P and shared-memory transports
# works around: NCCL falls back to plain sockets. Slower, but sockets cannot wedge the way a
# P2P mapping can.
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1

# INFO is required for DEBUG_SUBSYS to emit anything -- the previous attempt set the subsystem
# filter while leaving the level at WARN, so it logged 0 NCCL INFO lines and told us nothing.
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH

which python
which accelerate


# ---------------------------------------------------------------------------------------
# DRY RUN first. The multi-rank NCCL bring-up has deadlocked on 4 of 6 recent jobs, always at
# the first collective right after "Building contexts", burning 8-10h each. A hang is not a
# non-zero exit, so `set -e` alone cannot catch it -- `timeout` is what turns it into one.
# 8 docs at canvas 64 exercises the identical accelerate/NCCL path in ~2 min.
# ---------------------------------------------------------------------------------------
DRY_DIR=./results/_dryrun
rm -rf "$DRY_DIR"
echo "=== DRY RUN: 8 docs, canvas 64 (timeout 15m) ==="
if ! timeout 900 env LIMIT=8 LENGTHS="64" BASE_OUTPUT_PATH="$DRY_DIR" \
        bash scripts/eval_LLaDA_MathTrain_Baseline.sh; then
    rc=$?
    [ $rc -eq 124 ] && echo "DRY RUN TIMED OUT -- NCCL hang again; not starting the full run." \
                    || echo "DRY RUN FAILED (exit $rc); not starting the full run."
    exit $rc
fi
rm -rf "$DRY_DIR"
echo "=== DRY RUN OK -> proceeding to the full sweep ($(date -Is)) ==="

# ProbeLen on math_train, driven by the ACTUAL generation lengths measured in the canvas-1024
# uniform run (effective_tokens per problem), and by those lengths x1.25 capped at 1024.
#
# TASK=math_train is required: these CSVs are keyed by math_train doc_ids (3262 rows), which are
# unrelated to math500's 500. Output nests under results/probelen/actual_1024/<name>/math_train/
# so it cannot collide with the math500 ProbeLen runs (metrics/math500.py globs *.jsonl).
for csv in results/alloc_actual_math_train_1024.csv \
           results/alloc_actual_math_train_1024_x1.25.csv; do
    name="$(basename "$csv" .csv)"
    name="${name#alloc_actual_math_train_}"        # -> 1024  |  1024_x1.25
    echo "======================================================"
    echo "<<ProbeLen · actual lengths>> -> ${name}   ($(date -Is))"
    echo "  alloc_csv = ${csv}"
    echo "======================================================"
    TASK=math_train \
    ALLOC_CSV="./${csv}" \
    BASE_OUTPUT_PATH="./results/probelen/actual_len/${name}" \
        bash scripts/eval_LLaDA_ProbeLen.sh
done
echo "end=$(date -Is)"

# Stage-1 @ 1024 lives in its own job: scripts/reproduce_stage1.sbatch

# --- previously run, kept for reference ---
# bash scripts/eval_LLaDA_Baseline.sh          # math500 uniform baseline, job 1508255
# capture_task_features.py --canvases 64 --denoise-steps 0,8,16,32   # job 1508378
# for csv in dllm_eval/new_final/...                                 # job 1507893
