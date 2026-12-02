# Running on MIT ORCD Engaging

1. Log in once through the Engaging web portal (activates your account), then `ssh` to a login node.
2. Copy the project: `rsync -av --exclude .venv --exclude results --exclude checkpoints project/ <kerb>@<login-node>:~/project/`
3. `cd ~/project && bash cluster/setup.sh`
4. Submit jobs from `~/project`:
   - Leduc sweep: `sbatch cluster/sweep_cpu.sbatch <name> '<grid json>'`
   - Hold'em variants: `sbatch cluster/holdem_array.sbatch`, then `sbatch --dependency=afterok:<jobid> cluster/tournament.sbatch`
5. Check: `squeue -u $USER`, logs in `logs/`. Copy `results/` back with rsync to plot locally.

Why CPU partitions: the networks are tiny, and the cost is simulating games (Python + OpenSpiel C++),
so many CPU cores beat one GPU here. Free-tier limits (Nov 2026): mit_normal 12 h / 96 cores;
mit_normal_gpu 6 h / 2 GPUs; mit_preemptable 48 h but jobs can be killed.
Test small first: `srun -p mit_quicktest -c 4 -t 15 --pty bash`.

## GPU (JAX) experiments
1. `srun -p mit_normal_gpu -G l40s:1 -c 4 -t 30 --pty bash cluster/setup_gpu.sh` (installs jax[cuda12], runs the
   OpenSpiel equivalence test).
2. Quick throughput check (~5 min): `srun -p mit_normal_gpu -G h200:1 -c 8 -t 20 --pty .venv/bin/python jax_ppo.py
   --game leduc_poker --num_envs 16384 --updates 100 --evals 4 --seeds 2 --grid '{"magnet_coef":[0,0.2]}' --name gpu_test`
   The log prints total games/s; use it to size the real jobs to the 6 h limit.
3. Real sweep: `sbatch cluster/jax_gpu.sbatch <name> '<grid>' <games/update> <updates>`. Use `-G l40s:1` if H200s are queued.
