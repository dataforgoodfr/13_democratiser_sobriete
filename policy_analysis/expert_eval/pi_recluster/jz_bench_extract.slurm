#!/bin/bash
#SBATCH --job-name=bench-extract
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --hint=nomultithread
#SBATCH --account=utx@a100

# Benchmark a model on the 89-chunk gold_policy.jsonl extraction set.
# Usage (login node):
#   MODEL_DIR=$WORK/models/gemma-4-26B-A4B-it sbatch jz_bench_extract.slurm
#   MODEL_DIR=$WORK/models/Qwen4-35B-A3B sbatch --gres=gpu:2 --cpus-per-task=16 jz_bench_extract.slurm

module purge
conda deactivate 2>/dev/null || true
module load arch/a100
module load miniforge/26.9.4-2
conda activate "${VLLM_ENV:-$WORK/envs/vllm-latest}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/vllm_cache}

ROOT=${ROOT:-$WORK/pi_recluster}
BENCH_DIR=${BENCH_DIR:-$ROOT/bench}
MODEL_DIR=${MODEL_DIR:-$DSDIR/HuggingFace_Models/google/gemma-4-31B-it}
MODEL_TAG=${MODEL_TAG:-$(basename "$MODEL_DIR")}
PROMPT=${PROMPT:-../../policy_extraction/POLICIES_EXTRACTION_PROMPT.txt}
GOLD_POLICY=${GOLD_POLICY:-../../dspy_policies_and_taxonomy_extraction/model_training_data/gold_policy.jsonl}
TP=${TP:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | awk -F, '{print NF}')}

set -x
cd "$WORK/13_democratiser_sobriete/policy_analysis/expert_eval/pi_recluster"
mkdir -p "$BENCH_DIR"

ITEMS_FILE="$BENCH_DIR/extract_gold_items.jsonl"
if [ ! -f "$ITEMS_FILE" ]; then
    python - "$GOLD_POLICY" "$ITEMS_FILE" <<'PYEOF'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
with src.open() as fin, dst.open("w") as fout:
    for i, line in enumerate(fin):
        if not line.strip():
            continue
        rec = json.loads(line)
        fout.write(json.dumps({
            "policy_uid": f"gold_policy::{i:04d}",
            "openalex_id": "gold_policy",
            "chunk_idx": i,
            "text": rec["question"],
        }) + "\n")
PYEOF
fi

OUT_FILE="$BENCH_DIR/extract_${MODEL_TAG}.jsonl"
rm -f "$OUT_FILE"

srun python extract_vllm.py \
    --items "$ITEMS_FILE" \
    --out "$OUT_FILE" \
    --prompt "$PROMPT" \
    --model "$MODEL_DIR" \
    --tensor-parallel-size "$TP" \
    ${EXTRACT_EXTRA_ARGS:-}
