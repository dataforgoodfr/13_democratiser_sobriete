#!/bin/bash
# Submit head-to-head Jean Zay benchmarks (classification + extraction) for a
# list of local model directories.
#
# Usage (Jean Zay login node, from pi_recluster/):
#   bash jz_bench_suite.sh \
#       "$WORK/models/gemma-4-12B-it" \
#       "$WORK/models/gemma-4-26B-A4B-it" \
#       "$WORK/models/gemma-4-31B-it" \
#       "$WORK/models/Qwen4-35B-A3B:2"
#
# Append `:2` (or `:4`) to a model path to request multi-GPU TP (e.g. Qwen4-35B-A3B).
set -euo pipefail

ROOT=${ROOT:-$WORK/pi_recluster}
BENCH_DIR=${BENCH_DIR:-$ROOT/bench}
mkdir -p "$BENCH_DIR"

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <model_dir[:tp]> [<model_dir[:tp]> ...]" >&2
    exit 1
fi

for spec in "$@"; do
    model_dir="${spec%%:*}"
    tp="${spec#*:}"
    [ "$tp" = "$spec" ] && tp=1
    cpus=$((tp * 8))
    tag=$(basename "$model_dir")

    if [ ! -d "$model_dir" ]; then
        echo "[skip] model directory not found: $model_dir"
        continue
    fi

    echo "=== Submitting benchmarks for $tag (TP=$tp, CPUs=$cpus) ==="
    # 1a. Classification (full reasoning, baseline)
    ROOT="$BENCH_DIR" MODEL_DIR="$model_dir" MODEL_TAG="$tag" NO_REASONING=0 \
        sbatch --gres="gpu:$tp" --cpus-per-task="$cpus" jz_gold_gate.slurm
    # 1b. Classification (compact --no-reasoning, fast path)
    ROOT="$BENCH_DIR" MODEL_DIR="$model_dir" MODEL_TAG="$tag" NO_REASONING=1 \
        sbatch --gres="gpu:$tp" --cpus-per-task="$cpus" jz_gold_gate.slurm
    # 2. Policy extraction (89 gold chunks)
    BENCH_DIR="$BENCH_DIR" MODEL_DIR="$model_dir" MODEL_TAG="$tag" \
        sbatch --gres="gpu:$tp" --cpus-per-task="$cpus" jz_bench_extract.slurm
done

echo ""
echo "After jobs complete, aggregate with:"
echo "  python summarize_bench.py --bench-dir \"$BENCH_DIR\" --gold gold/gold.parquet"
