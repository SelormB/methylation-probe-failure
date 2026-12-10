#!/bin/bash
# Finish the methylation project on one A100:
#  1. stage 1 HMM to convergence (cap 150 iterations), with and without the missingness emission
#  2. stage 2 imputation rerun on the converged states
#  3. figures + numbers.txt (cluster-generated)
#  4. pack results, figures and logs into ~/methyl_results.tar.gz
#SBATCH -J mm_finish
#SBATCH -A cis260991-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/50_finish_%j.out
set -u
cd ~/methyl_mnar
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
$VENV/bin/python -c "import matplotlib" 2>/dev/null || $VENV/bin/pip install -q matplotlib
for P in TCGA-HNSC TCGA-LUSC; do
  $VENV/bin/python src/30_hmm_stage1.py $DATA $P --iters 150
done
for P in TCGA-HNSC TCGA-LUSC; do
  $VENV/bin/python src/40_impute_stage2.py $DATA $P
done
$VENV/bin/python src/41_figures.py $DATA figures
mkdir -p results && cp $DATA/results/hmm1_* $DATA/results/impute2_* results/
cd ~ && tar czf methyl_results.tar.gz methyl_mnar/results methyl_mnar/figures methyl_mnar/logs methyl_mnar/pilot/*.txt
echo "DONE -> ~/methyl_results.tar.gz"
