#!/bin/bash
#SBATCH --job-name=suff-classify
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
#SBATCH --account=utx@a100
#SBATCH --array=0-39

# Full-corpus classification as a pool of queue workers. Each array task
# loads the model once, then pulls 8k-row work units from the filesystem
# queue until it is drained — so the job is:
#   - parallel: any array width works; workers never overlap on a unit
#     (claims are atomic renames on the shared FS, see fsqueue.py);
#   - idempotent: resubmitting after a crash or walltime kill first returns
#     stale claims to the queue, and unit outputs are written tmp-then-rename,
#     so nothing is double-counted and nothing is lost but the in-flight unit.
#
# Prerequisites: bash jz_prefetch.sh on a login node (data, model weights,
# queue), and jz_gold_gate.slurm SHIPped:
#     gold=$(sbatch --parsable jz_gold_gate.slurm)
#     sbatch --dependency=afterok:$gold jz_classify.slurm
#
# Monitoring: key events land in $PIPELINE_EVENTS_DIR as JSONL; ship them to
# Logfire from a login node with logfire_relay.py (compute nodes are offline).

module purge
conda deactivate 2>/dev/null || true
module load arch/a100
module load miniforge/26.9.4-2
conda activate "${VLLM_ENV:-$WORK/envs/vllm-latest}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Compute nodes are offline — fail fast on any accidental hub call.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/vllm_cache}

ROOT=${ROOT:-$WORK/pi_recluster}
QUEUE_DIR=${QUEUE_DIR:-$ROOT/queue}
OUT_DIR=${OUT_DIR:-$ROOT/outputs}
MODEL_DIR=${MODEL_DIR:-$DSDIR/HuggingFace_Models/google/gemma-4-31B-it}
export PROMPTS_VERSION=${PROMPTS_VERSION:-v1}
export PIPELINE_EVENTS_DIR=${PIPELINE_EVENTS_DIR:-$ROOT/events}
NO_REASONING=${NO_REASONING:-0}
REASONING_FLAG=""
[ "$NO_REASONING" = "1" ] && REASONING_FLAG="--no-reasoning"

set -x
cd "$WORK/13_democratiser_sobriete/policy_analysis/expert_eval/pi_recluster"

# Return units abandoned by killed workers once (task 0) to avoid GPFS scans from every task.
if [ "${SLURM_ARRAY_TASK_ID:-0}" = "0" ]; then
    python fsqueue.py requeue-stale --root "$QUEUE_DIR" --ttl "${STALE_TTL:-7200}"
fi

srun python classify_vllm.py \
    --queue-dir "$QUEUE_DIR" \
    --out-dir "$OUT_DIR" \
    --few-shot gold/few_shot_v1.jsonl \
    --model "$MODEL_DIR" \
    $REASONING_FLAG \
    ${CLASSIFY_EXTRA_ARGS:-}
