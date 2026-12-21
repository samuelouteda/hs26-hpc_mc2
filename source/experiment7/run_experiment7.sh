#!/bin/bash
#SBATCH --job-name=experiment7
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/experiment7_%j.log
#SBATCH --error=logs/experiment7_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Experiment 7 started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE"

mkdir -p logs runs/experiment7

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information"
nvidia-smi

echo "Python environment"
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"

echo "Checking torch.compile availability"
python -c "import torch; print('torch.compile:', hasattr(torch, 'compile'))"

echo "Running Experiment 7 benchmark..."
python -u -m source.experiment7.benchmark

echo "Experiment 7 benchmark finished: $(date)"
