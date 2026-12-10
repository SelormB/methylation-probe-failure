#!/bin/bash
# Phase 2 summary across all completed projects: tables, figures, numbers; packs results to ~/methyl_pancancer.tar.gz
#SBATCH -J mm_pansum
#SBATCH -A cis260991-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o logs/61_pansum_%j.out
set -u
cd ~/methyl_mnar
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
$VENV/bin/python src/42_pancancer_summary.py $DATA figures_pancancer
mkdir -p results/pancancer && cp $DATA/results/hmm1_*_converged.txt $DATA/results/impute2_* results/pancancer/ 2>/dev/null
cp figures_pancancer/pancancer_*.csv results/pancancer/ 2>/dev/null
for P in $(ls -d $DATA/TCGA-* | xargs -n1 basename); do
  echo "$P files $(du -sh $DATA/$P/files 2>/dev/null | cut -f1) arrays $(du -sh $DATA/$P/arrays 2>/dev/null | cut -f1)"
done > results/pancancer/storage.txt
cd ~ && tar czf methyl_pancancer.tar.gz methyl_mnar/results/pancancer methyl_mnar/figures_pancancer methyl_mnar/logs/60_pan_* methyl_mnar/logs/61_pansum_*
echo "DONE -> ~/methyl_pancancer.tar.gz"
