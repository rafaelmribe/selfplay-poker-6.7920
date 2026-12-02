#!/bin/bash
# Many PPO runs in parallel on one GPU (seeds x hyperparameters vmapped), exact exploitability via OpenSpiel.
#   sbatch cluster/jax_gpu.sbatch leduc_bigbatch '{"magnet_coef":[0,0.05,0.2],"pool_prob":[0,0.5]}' 16384 3000
# Args: name, grid JSON, games per update, number of updates, [base JSON], [seeds=3].
# An 18-run x 100M-game Leduc sweep takes ~10 min on an H200, so 1 h is plenty; short limits start sooner.
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 15
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --exclude=node3101
# node3101 has an H200 but JAX's CUDA plugin fails there and silently falls back to CPU (~50x slower).
cd "$SLURM_SUBMIT_DIR"
NAME=$1; GRID=$2; ENVS=${3:-16384}; UPDATES=${4:-3000}; BASE=${5:-'{"lr":3e-4}'}; SEEDS=${6:-3}
nvidia-smi --query-gpu=name,memory.total --format=csv
# Guard: if JAX cannot use the GPU on this node, resubmit excluding it (max 4 hops) instead of crawling on CPU.
if ! .venv/bin/python -c "import jax,sys; sys.exit(0 if jax.devices()[0].platform=='gpu' else 1)" 2>/dev/null; then
  BAD="node3101,${EXCL_EXTRA:+$EXCL_EXTRA,}$SLURMD_NODENAME"
  HOPS=$(( ${HOPS:-0} + 1 ))
  echo "JAX sees no GPU on $SLURMD_NODENAME; hop $HOPS, resubmitting excluding $BAD"
  if [ "$HOPS" -le 4 ]; then
    sbatch -J "$SLURM_JOB_NAME" -t "$(squeue -h -j "$SLURM_JOB_ID" -o %l)" --exclude="$BAD" \
      --export=ALL,HOPS=$HOPS,EXCL_EXTRA="${BAD#node3101,}" cluster/jax_gpu.sbatch "$@"
  fi
  exit 1
fi
.venv/bin/python jax_ppo.py --game leduc_poker --name "$NAME" --grid "$GRID" --base "$BASE" \
  --num_envs "$ENVS" --updates "$UPDATES" --evals 60 --seeds "$SEEDS"
