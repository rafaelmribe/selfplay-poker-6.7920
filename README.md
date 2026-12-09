# Self-Play Needs an Anchor

MIT 6.7920 (Fall 2026) final project, Maria Arakelyan and Rafael Ribeiro.

**Question.** Does self-play PPO learn poker equilibria, and what keeps it from drifting away from them?

**Thesis.** Self-play needs an anchor, and the anchor must be strong relative to the payoffs.

## Where things are

| Folder | Contents |
|---|---|
| `code/` | All experiments: game implementations, PPO trainers, analysis/plot scripts, `cluster/` Slurm scripts for MIT ORCD |
| `code/results/` | Raw results (JSON): `jax/` (von Neumann, Kuhn, Leduc runs), `holdem/` (Hold'em training, robustness, folds) |
| `code/checkpoints/` | Trained Hold'em agents (`holdem__<variant>__s<seed>.pt`, 8 variants × 3 seeds) |
| `figures/` | Every figure the scripts produce (`figs_*.png`) |
| `archive/truco/` | A dropped direction (heads-up Truco engine and CFR solver) |

## Main results (summaries with all numbers)

- **Leduc, magnet strength threshold:** `code/results/jax/reward_scale_summary.md`. Plain self-play drifts away from equilibrium. A KL magnet fixes this only above a threshold, and the threshold grows in proportion to the reward scale (λ* ∝ c under Adam, not c² as plain mirror descent predicts). Figures: `figs_scale_collapse*.png`, `figs_reward_scale*.png`, `figs_lrdecay.png`, `figs_magnet_sweep.png`, `figs_leduc_gpu.png`.
- **Hold'em fix:** `code/results/holdem/fix_summary.md`. Magnet + exploiting bots in training is the only variant that beats always-raise (+231 mbb/hand) and is ahead against held-out bots (+134). Figures: `figs_holdem_robust.png`, `figs_holdem_folds_compact.png`.
- **Small games:** `code/README.md` (running log of the early von Neumann / Kuhn / CFR experiments).

## Running the code

```bash
cd code
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python open_spiel numpy matplotlib torch "jax[cuda12]" optax   # use plain jax on a Mac
```

Run every script from `code/`; figures land in `../figures/`. The scripts are numbered in the order they were written:

| Script | What it does |
|---|---|
| `01`–`05` | CFR+ baselines, von Neumann poker, method comparison (CPU, PyTorch / OpenSpiel) |
| `jax_poker.py`, `jax_ppo.py` | GPU self-play PPO for Kuhn / Leduc / von Neumann (vmapped over seeds × hyperparameters; exact exploitability; resumable) |
| `06_holdem.py`, `holdem.py`, `poker_rl.py` | Hold'em PPO training (8 variants) and rule-based bots |
| `10`–`16` | Hold'em analysis: tournament, fold diagnostic, robustness vs. held-out bots |
| `12`, `14`, `17`–`19` | Leduc analysis: drift curves, magnet sweep, threshold toy model, reward-scale test |

The Leduc sweeps take about 10 minutes each on one H200 GPU (`cluster/jax_gpu.sbatch`). Each Hold'em run takes about 2–3 hours on 4 CPUs (`cluster/holdem_array.sbatch`). On ORCD, use `orcd-login.mit.edu`. Node `node3101` is excluded because JAX can't find the GPU there and silently falls back to the CPU.
