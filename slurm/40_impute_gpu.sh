#!/bin/bash
# Stage 2: imputation + masked validation + downstream (HNSC, LUSC). Runs on the GPU allocation
# (the CPU allocation is nearly used up); the work itself is NumPy on the node's cores.
#SBATCH -J mm_imp2
#SBATCH -A cis260991-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 03:00:00
#SBATCH -o logs/40_impute_%j.out
set -u
cd ~/methyl_mnar
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
for P in TCGA-HNSC TCGA-LUSC; do
  $VENV/bin/python src/40_impute_stage2.py $DATA $P
done
mkdir -p results && cp $DATA/results/impute2_* results/
