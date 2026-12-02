#!/bin/bash
# PPO hyperparameter sweep on one CPU node (each run uses one core).
#   sbatch cluster/sweep_cpu.sbatch leduc_ppo_B '{"lr":[1e-4,3e-4],"magnet_coef":[0,0.05,0.2,0.5],"magnet_every":[10,50,200]}'
#SBATCH -p mit_normal
#SBATCH -c 48
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
NAME=$1; GRID=$2; BASE=${3:-'{}'}
.venv/bin/python 05_sweep.py --name "$NAME" --game leduc_poker --episodes 4000000 \
  --grid "$GRID" --base "$BASE" --seeds 0 1 2 --workers $SLURM_CPUS_PER_TASK
