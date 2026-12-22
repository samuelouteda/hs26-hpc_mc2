#!/bin/bash
#SBATCH --job-name=experiment4
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment4_%j.log
#SBATCH --error=logs/experiment4_%j.err

set -euo pipefail

echo "Experiment 4 started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE"

mkdir -p logs runs/experiment4

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information"
nvidia-smi

echo "Python environment"
python --version
python -c "import torch, torchlens; print('PyTorch:', torch.__version__); print('TorchLens:', torchlens.__version__ if hasattr(torchlens, '__version__') else 'installed')"

echo "Running Experiment..."
python -m source.experiment4.benchmark_overhead

echo "Experiment 4 finished: $(date)"
