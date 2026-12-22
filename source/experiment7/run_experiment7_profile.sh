#!/bin/bash
#SBATCH --job-name=experiment7_profile
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment7_profile_%j.log
#SBATCH --error=logs/experiment7_profile_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs runs/experiment7/profiles

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "Experiment 7 profiling started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

nvidia-smi

python -u -m source.experiment7.profile_sdpa

echo "Experiment 7 profiling finished: $(date)"
