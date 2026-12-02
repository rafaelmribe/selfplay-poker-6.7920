#!/bin/bash
# Full heads-up Truco Mineiro CFR+ (face-down off) on one ORCD CPU node.
#   sbatch truco/cfr.sbatch                 # from ~/project; resubmit to continue (resumes from checkpoint)
#   ITERS=4000 sbatch truco/cfr.sbatch
# Memory: 3.6 GB for regrets + average strategy (float32) + ~0.5 GB index; checkpoint file ~3.6 GB.
#SBATCH -J truco_cfr
#SBATCH -p mit_normal
#SBATCH -c 48
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o logs/truco_cfr_%j.log
set -e
cd "${SLURM_SUBMIT_DIR:-$HOME/project}"
mkdir -p logs results/truco
g++ -O3 -march=native -fopenmp -std=c++17 -o truco/truco_cfr truco/truco_cfr.cpp
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-48}
export OMP_PROC_BIND=spread
truco/truco_cfr --copies 3,4,4,2,4,4,4,3,4,4,1,1,1,1 --iters "${ITERS:-2000}" --eval "${EVAL:-50}" \
  --out results/truco/mineiro_fd0 --resume
