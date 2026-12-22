#!/bin/bash
#SBATCH --job-name=check-env
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=check-env-%j.log

set -euo pipefail

echo "=== Before activation ==="
which python || true

source /home2/$USER/envs/mc2/bin/activate

echo "=== After activation ==="
which python
python --version
echo "VIRTUAL_ENV=$VIRTUAL_ENV"

python -m pip show torch torchvision || true

python -c "import torch; print('Torch:', torch.__version__)"
python -c "import torchvision; print('Torchvision:', torchvision.__version__)"
