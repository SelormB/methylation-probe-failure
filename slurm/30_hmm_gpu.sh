#!/bin/bash
# Stage 1 HMM on one A100 for HNSC and LUSC (with and without the missingness emission).
#SBATCH -J mm_hmm1
#SBATCH -A cis260991-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH -t 03:00:00
#SBATCH -o logs/30_hmm_%j.out
set -u
cd ~/methyl_mnar
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
nvidia-smi --query-gpu=name,memory.total --format=csv
$VENV/bin/python src/30_hmm_stage1.py --selftest --iters 15 --tumor-chunk 12 | tail -12
for P in TCGA-HNSC TCGA-LUSC; do
  $VENV/bin/python src/30_hmm_stage1.py $DATA $P --iters 40
done
mkdir -p results && cp $DATA/results/hmm1_*.txt results/
