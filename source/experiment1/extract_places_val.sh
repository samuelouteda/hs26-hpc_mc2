#!/bin/bash
#SBATCH --job-name=places365-extract
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=places365-extract-%j.log

set -euo pipefail

ROOT="/scratch/$USER/places365/data"
cd "$ROOT"

echo "Extracting Places365"
date

echo "=== Extracting metadata ==="
tar -xf filelist_places365-standard.tar

echo "=== Extracting validation images ==="
tar -xf val_256.tar

echo "=== Checking extracted files ==="
test -f categories_places365.txt
test -f places365_val.txt
test -d val_256

echo "Metadata and image directory found."

echo "=== Image count ==="
find val_256 -maxdepth 1 -type f -name '*.jpg' | wc -l

echo "=== Disk usage ==="
du -sh .

echo "Extraction completed"
date
