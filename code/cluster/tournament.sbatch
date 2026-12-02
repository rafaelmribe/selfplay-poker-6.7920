#!/bin/bash
# After the array finishes:  sbatch --dependency=afterany:<ARRAY_JOB_ID> cluster/tournament.sbatch
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8
.venv/bin/python 06_holdem.py tournament --deals 20000
