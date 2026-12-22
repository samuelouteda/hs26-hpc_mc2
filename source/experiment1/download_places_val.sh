#!/bin/bash
#SBATCH --job-name=places365-val
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=places365-download-%j.log

set -euo pipefail

ROOT="/scratch/$USER/places365/data"
mkdir -p "$ROOT"
cd "$ROOT"

echo "Starting Places365 download"
echo "Node: $(hostname)"
echo "Root: $ROOT"
date

# Download the official metadata and validation archive.
BASE="https://data.csail.mit.edu/places/places365"

curl -fL --retry 3 \
    "$BASE/filelist_places365-standard.tar" \
    -o filelist_places365-standard.tar

curl -fL --retry 3 \
    "$BASE/val_256.tar" \
    -o val_256.tar

echo "=== Archive contents ==="
tar -tf filelist_places365-standard.tar | head -20
tar -tf val_256.tar | head -20

echo "=== Extracting metadata ==="
tar -xf filelist_places365-standard.tar

echo "=== Extracting validation images ==="
tar -xf val_256.tar

echo "=== Resulting files ==="
ls -lh
ls -ld val_256

echo "Download and extraction completed"
date
