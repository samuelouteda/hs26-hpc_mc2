#!/bin/bash
#SBATCH --job-name=experiment3
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment3_%j.log
#SBATCH --error=logs/experiment3_%j.err

set -euo pipefail

echo "Experiment 3 started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

mkdir -p logs runs/experiment3

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information:"
nvidia-smi

echo "Running experiment..."
python -m source.experiment3.profile_gpu

echo "Experiment 3 finished: $(date)"
