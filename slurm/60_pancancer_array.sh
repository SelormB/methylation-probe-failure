#!/bin/bash
# Phase 2: every TCGA cancer type with 450K data. One array task per project:
# download -> build arrays -> HMM to convergence (missingness model only) -> imputation + masked validation.
# Runs on the GPU allocation (the CPU allocation is used up). At most 6 tasks at once.
#SBATCH -J mm_pan
#SBATCH -A cis260991-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 12:00:00
#SBATCH --array=0-32%6
#SBATCH -o logs/60_pan_%A_%a.out
set -u
cd ~/methyl_mnar
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
PROJECTS=(ACC BLCA BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LAML LGG LIHC LUAD LUSC MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THCA THYM UCEC UCS UVM)
P=TCGA-${PROJECTS[$SLURM_ARRAY_TASK_ID]}
echo "== $P"
if [ -s $DATA/results/impute2_${P}.txt ] && [ -s $DATA/$P/arrays/hmm1_state.npy ]; then
  echo "$P already complete (stage 1 + 2); skipping"; exit 0
fi
$VENV/bin/python src/10_download.py $DATA $P || exit 1
N=$($VENV/bin/python -c "import json;print(len(json.load(open('$DATA/$P/manifest.json'))))")
echo "$P: $N complete tumors"
if [ "$N" -lt 30 ]; then echo "$P: fewer than 30 tumors with 450K + IDAT + copy number; skipping"; exit 0; fi
$VENV/bin/python src/11_build.py $DATA $P ref/hm450_hg38_probes.tsv.gz || exit 1
$VENV/bin/python src/30_hmm_stage1.py $DATA $P --iters 150 --miss-only || exit 1
$VENV/bin/python src/40_impute_stage2.py $DATA $P || exit 1
echo "$P done"
