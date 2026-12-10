#!/bin/bash
# Download (HNSC + LUSC), build arrays, and create the Python environment for the GPU stage.
# CPU, 2 cores: about 1-2 h expected, so about 2-4 SU of the CPU allocation.
#SBATCH -J mm_data
#SBATCH -A cis260991
#SBATCH -p shared
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --mem=3500M
#SBATCH -t 03:30:00
#SBATCH -o logs/10_data_%j.out
set -u
cd ~/methyl_mnar
module load anaconda 2>/dev/null || module load python 2>/dev/null || true
export DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
export VENV=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/venv
mkdir -p $DATA
# environment for the GPU stage (PyTorch with CUDA), built once
if [ ! -x $VENV/bin/python ]; then
  python3 -m venv $VENV && $VENV/bin/pip install -q --upgrade pip && $VENV/bin/pip install -q numpy pandas torch
fi
$VENV/bin/python -c "import torch, numpy, pandas; print('env ok, torch', torch.__version__)"
$VENV/bin/python src/10_download.py $DATA TCGA-HNSC TCGA-LUSC
for P in TCGA-HNSC TCGA-LUSC; do
  $VENV/bin/python src/11_build.py $DATA $P ref/hm450_hg38_probes.tsv.gz
done
du -sh $DATA
