#!/bin/bash
#SBATCH --job-name=policy-extract
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --hint=nomultithread
#SBATCH --account=utx@a100
#SBATCH --array=0-39

# Policy extraction as a pool of queue workers — successor to
# policy_extraction/jz_policy_extraction.sh with idempotent resubmit
# (no duplicate rows on restart) and monitoring events.
#
# Prerequisites (login node, in pi_recluster/):
#   python chunk_corpus.py --corpus "$ROOT/corpus/*.parquet" \
#       --out "$ROOT/chunked_corpus.parquet" \
#       --tokenizer "$DSDIR/HuggingFace_Models/Qwen/Qwen3-Embedding-0.6B"
#   python build_extract_input.py --chunks "$ROOT/chunked_corpus.parquet" \
#       --out "$ROOT/extract/items.jsonl"
#   python build_queue.py --items "$ROOT/extract/items.jsonl" \
#       --queue-dir "$ROOT/extract/queue" \
#       --exclude-done-from "$ROOT/extract/outputs" --rebuild
#
# Afterwards (login node): python merge_extraction.py \
#       --outputs "$ROOT/extract/outputs" --out "$ROOT/policies.parquet"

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
QUEUE_DIR=${QUEUE_DIR:-$ROOT/extract/queue}
OUT_DIR=${OUT_DIR:-$ROOT/extract/outputs}
MODEL_DIR=${MODEL_DIR:-$DSDIR/HuggingFace_Models/google/gemma-4-31B-it}
PROMPT=${PROMPT:-../../policy_extraction/POLICIES_EXTRACTION_PROMPT.txt}
export PIPELINE_EVENTS_DIR=${PIPELINE_EVENTS_DIR:-$ROOT/events}

set -x
cd "$WORK/13_democratiser_sobriete/policy_analysis/expert_eval/pi_recluster"

if [ "${SLURM_ARRAY_TASK_ID:-0}" = "0" ]; then
    python fsqueue.py requeue-stale --root "$QUEUE_DIR" --ttl "${STALE_TTL:-7200}"
fi

srun python extract_vllm.py \
    --queue-dir "$QUEUE_DIR" \
    --out-dir "$OUT_DIR" \
    --prompt "$PROMPT" \
    --model "$MODEL_DIR" \
    ${EXTRACT_EXTRA_ARGS:-}
