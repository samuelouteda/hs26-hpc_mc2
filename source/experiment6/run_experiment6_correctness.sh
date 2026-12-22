#!/bin/bash
#SBATCH --job-name=experiment6_check
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment6_check_%j.log
#SBATCH --error=logs/experiment6_check_%j.err

set -euo pipefail

echo "Experiment 6 correctness check started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

mkdir -p logs runs/experiment6

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information"
nvidia-smi

echo "Python environment"
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"

echo "Running correctness check..."
python -m source.experiment6.check_correctness

echo "Correctness check finished: $(date)"