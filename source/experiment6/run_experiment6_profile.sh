#!/bin/bash
#SBATCH --job-name=exp6_profile
#SBATCH --partition=p3080
#SBATCH --gres=gpu:rtx_3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/experiment6_profile_%j.log
#SBATCH --error=logs/experiment6_profile_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs
mkdir -p runs/experiment6/traces

source /home2/samueljesus_o_students_fhnw/envs/mc2/bin/activate

echo "Experiment 6 profiling started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

nvidia-smi

python -m source.experiment6.profile_traces

echo "Experiment 6 profiling finished: $(date)"
