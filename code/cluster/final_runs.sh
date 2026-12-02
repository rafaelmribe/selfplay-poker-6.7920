#!/bin/bash
# Final experiments for the presentation (deck due 12/6). Run from ~/project on an ORCD login node.
#   bash cluster/final_runs.sh test      # ~10 min GPU check: prints Leduc games/s on an H200
#   bash cluster/final_runs.sh submit    # submits everything below
#   GAMES=200000000 bash cluster/final_runs.sh submit   # override the per-run game budget
#
# Leduc: batch size {4k,16k,64k} x magnet {0,0.2,1.0} x pool {0,0.5} x 3 seeds, same game budget per run,
#        one GPU job per batch size (18 vmapped runs each). magnet 1.0 tests scaling the KL to Leduc's payoffs.
# Hold'em: 4 variants x 3 seeds x 20M hands (CPU array), then a 100k-deal tournament once all succeed.
#
# Every job saves results and full training state at each evaluation and resumes automatically when
# the same command is resubmitted (state in checkpoints/jax, checkpoints/resume, results/holdem/tournament_partial_*):
#   Leduc job killed:      sbatch -J leduc_b16384 cluster/jax_gpu.sbatch leduc_final_b16384 '<same grid>' 16384 <same updates>
#   Hold'em task killed:   sbatch --array=<task id> cluster/holdem_array.sbatch
#   Tournament killed:     sbatch cluster/tournament.sbatch
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
GRID='{"magnet_coef":[0,0.2,1.0],"pool_prob":[0,0.5]}'
GAMES=${GAMES:-100000000}   # games per run; pick it from the test so the slowest job fits in 6 h

case "$1" in
  test)
    srun -p mit_normal_gpu -G h200:1 -c 8 -t 20 .venv/bin/python jax_ppo.py --game leduc_poker \
      --num_envs 16384 --updates 100 --evals 4 --seeds 3 --grid "$GRID" --name gpu_test
    echo "18 runs x 1.64M games each. Total games/s above; 6 h budget per job => GAMES <= 6*3600*rate/18 (leave ~30% for evals)."
    ;;
  submit)
    for ENVS in 4096 16384 65536; do
      UPD=$((GAMES / ENVS))
      sbatch -J leduc_b$ENVS cluster/jax_gpu.sbatch "leduc_final_b$ENVS" "$GRID" "$ENVS" "$UPD"
    done
    AID=$(sbatch --parsable cluster/holdem_array.sbatch)
    sbatch --dependency=afterany:$AID cluster/tournament.sbatch
    squeue -u "$USER"
    ;;
  *) echo "usage: $0 test|submit"; exit 1 ;;
esac
