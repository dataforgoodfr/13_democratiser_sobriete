#!/bin/bash
#SBATCH --job-name=suff-gold-gate
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --hint=nomultithread
#SBATCH --account=utx@a100

# Gold preflight: classify the 770 expert-gold rows, then validate_gold.py
# decides SHIP / BORDERLINE / DO_NOT_SCALE via its exit code. Submit the full
# run gated on it:
#     gold=$(sbatch --parsable jz_gold_gate.slurm)
#     sbatch --dependency=afterok:$gold jz_classify.slurm
#
# Prerequisite: bash jz_prefetch.sh on a login node (data + model weights).
# For pass-2: export PROMPTS_VERSION=pass2 before sbatch (it is forwarded).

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
MODEL_DIR=${MODEL_DIR:-$DSDIR/HuggingFace_Models/google/gemma-4-31B-it}
MODEL_TAG=${MODEL_TAG:-$(basename "$MODEL_DIR")}
export PROMPTS_VERSION=${PROMPTS_VERSION:-v1}
export PIPELINE_EVENTS_DIR=${PIPELINE_EVENTS_DIR:-$ROOT/events}
NO_REASONING=${NO_REASONING:-0}
REASONING_FLAG=""
[ "$NO_REASONING" = "1" ] && REASONING_FLAG="--no-reasoning"
TP=${TP:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | awk -F, '{print NF}')}

set -x
cd "$WORK/13_democratiser_sobriete/policy_analysis/expert_eval/pi_recluster"

OUT_FILE="$ROOT/gold_predictions_${MODEL_TAG}_${PROMPTS_VERSION}${NO_REASONING:+_nr${NO_REASONING}}.jsonl"

# Idempotent: reruns resume from the append-mode output.
srun python classify_vllm.py \
    --items gold/to_classify.jsonl \
    --out "$OUT_FILE" \
    --few-shot gold/few_shot_v1.jsonl \
    --exclude-ids gold/few_shot_v1_ids.txt \
    --model "$MODEL_DIR" \
    --tensor-parallel-size "$TP" \
    $REASONING_FLAG \
    ${CLASSIFY_EXTRA_ARGS:-}

python validate_gold.py \
    --classifications "$OUT_FILE" \
    --gold gold/gold.parquet
