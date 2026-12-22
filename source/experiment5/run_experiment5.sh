#!/bin/bash
#SBATCH --job-name=experiment5
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment5_%j.log
#SBATCH --error=logs/experiment5_%j.err

set -euo pipefail

echo "Experiment 5 started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE"

mkdir -p logs runs/experiment5

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "GPU information"
nvidia-smi

echo "Python environment"
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"

echo "Starting GPU utilization sampling"
nvidia-smi \
    --query-gpu=timestamp,utilization.gpu,memory.used \
    --format=csv,noheader,nounits \
    -lms 200 > runs/experiment5/gpu_utilization.csv &
GPU_MONITOR_PID=$!

cleanup() {
    kill "$GPU_MONITOR_PID" 2>/dev/null || true
    wait "$GPU_MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Running Experiment..."
python -m source.experiment5.benchmark

echo "Experiment 5 finished: $(date)"