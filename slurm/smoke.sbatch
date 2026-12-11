#!/bin/bash
#SBATCH --job-name=detective_smoke
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
# Run core tests and one tiny real-dataset experiment on a compute node.
python -m unittest discover -s tests -v
python -u src/train.py --episodes 100 --eval-episodes 50 --out smoke_results
