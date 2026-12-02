#!/bin/bash
# Hold'em PPO variants x seeds as a job array (4 variants x 3 seeds = 12 tasks).
#   sbatch cluster/holdem_array.sbatch                                   (original 4 variants)
#   VARIANTS="ppo_magnet1 ppo_pool_magnet1 ppo_bots ppo_bots_magnet1" sbatch cluster/holdem_array.sbatch
# 20M hands took ~1.5 h per task on ORCD (Nov 30); tasks save state at every eval and resume on resubmit.
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 3:00:00
#SBATCH --array=0-11
#SBATCH -o logs/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
cd "$SLURM_SUBMIT_DIR"
VARIANTS=(${VARIANTS:-ppo ppo_pool ppo_magnet ppo_pool_magnet})   # override: VARIANTS="a b c d" sbatch ...
V=${VARIANTS[$((SLURM_ARRAY_TASK_ID % 4))]}
S=$((SLURM_ARRAY_TASK_ID / 4))
export OMP_NUM_THREADS=4
.venv/bin/python 06_holdem.py train --variant "$V" --seed "$S" --episodes 20000000 --evals 40 --threads 4
