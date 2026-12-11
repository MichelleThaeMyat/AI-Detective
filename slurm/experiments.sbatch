#!/bin/bash
#SBATCH --job-name=detective
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --array=0-119%8
#SBATCH --output=logs/detective_%A_%a.out
#SBATCH --error=logs/detective_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 4 flip probabilities x 3 unknown probabilities x 10 seeds.
noises=(0 .05 .10 .20); unknowns=(0 .10 .20); seeds=(42 123 2026 3407 5678 11 73 99 314 2718)
i=$SLURM_ARRAY_TASK_ID
python -u src/train.py --noise "${noises[$((i/30))]}" --unknown "${unknowns[$(((i/10)%3))]}" --seed "${seeds[$((i%10))]}" --episodes "${EPISODES:-50000}" --eval-episodes "${EVAL_EPISODES:-5000}" --out "${RESULTS_DIR:-results}"
