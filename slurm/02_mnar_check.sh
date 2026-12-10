#!/bin/bash
#SBATCH -J methyl_pilot
#SBATCH -A cis260991
#SBATCH -p shared
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/02_mnar_%j.out
set -u
cd ~/methyl_mnar
module load anaconda 2>/dev/null || module load python 2>/dev/null || true
python3 -c "import numpy, pandas" 2>/dev/null || python3 -m pip install --user -q numpy pandas
DATA=${SCRATCH:-/anvil/scratch/$USER}/methyl_mnar/data
python3 pilot/02_mnar_check.py TCGA-HNSC 120 "$DATA" pilot/02_mnar_check.txt
