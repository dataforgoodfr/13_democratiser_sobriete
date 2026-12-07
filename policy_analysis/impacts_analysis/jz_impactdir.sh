#!/bin/bash
#SBATCH --job-name=ImpactDirExtraction # nom du job
#SBATCH --output=ImpactDirExtraction%j.out # fichier de sortie (%j = job ID)
#SBATCH --error=ImpactDirExtraction%j.err # fichier d’erreur (%j = job ID)
#SBATCH --constraint=a100 # demander des GPU A100 80 Go
#SBATCH --nodes=1 # reserver 1 nœud
#SBATCH --ntasks=1 # reserver 1 tache (ou processus)
#SBATCH --gres=gpu:1 # reserver 1 GPU par noeud
#SBATCH --cpus-per-task=8 # reserver 8 CPU par tache (et memoire associee)
#SBATCH --time=06:00:00 # temps maximal d’allocation "(HH:MM:SS)"
#SBATCH --hint=nomultithread # desactiver l’hyperthreading
#SBATCH --account=utx@a100 # comptabilite A100
#SBATCH --array=0-39 # 40 workers en parallele (NJOBS lu via SLURM_ARRAY_TASK_COUNT)

module purge # nettoyer les modules herites par defaut
conda deactivate # desactiver les environnements herites par defaut
module load arch/a100 # selectionner les modules compiles pour les A100
module load miniforge/26.9.4-2
conda activate "${VLLM_ENV:-$WORK/envs/vllm-latest}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/vllm_cache}
export MODEL_NAME=${MODEL_NAME:-google/gemma-4-26B-A4B-it}
set -x # activer l’echo des commandes
cd $WORK/13_democratiser_sobriete/policy_analysis
srun python vllm_impact_direction_extraction.py
