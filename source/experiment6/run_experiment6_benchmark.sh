#!/bin/bash
#SBATCH --job-name=experiment6
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/experiment6_%j.log
#SBATCH --error=logs/experiment6_%j.err

set -euo pipefail

echo "Experiment 6 started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE"

mkdir -p logs runs/experiment6

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information"
nvidia-smi

echo "Python environment"
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"

echo "Checking torch.compile availability"
python -c "import torch; print('torch.compile:', hasattr(torch, 'compile'))"

echo "Running Experiment 6 benchmark..."
python -m source.experiment6.benchmark

echo "Experiment 6 benchmark finished: $(date)"