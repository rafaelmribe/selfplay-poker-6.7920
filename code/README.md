# Poker self-play project (6.7920)

Ladder: von Neumann poker -> Kuhn -> Leduc -> limit hold'em.

## Setup
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python open_spiel numpy matplotlib
```

## Scripts
| File | What it does | Runtime (laptop) |
|---|---|---|
| `01_cfr_baseline.py` | CFR+ on Kuhn and Leduc (OpenSpiel); exploitability curve, game values | ~45 s |
| `vn_poker.py` | Von Neumann poker on a hand grid: exact value, best responses, exploitability, closed-form equilibrium | — |
| `02_vn_selfplay_demo.py` | Naive self-play (last vs. average iterate) vs. MMD on von Neumann poker | ~3 s |

## First results
- Kuhn (CFR+, 2000 iters): exploitability 4e-5, value -0.05556 (= -1/18). P(bet) with J = 0.223, with K = 0.668 = 3 x 0.223, as the equilibrium family requires.
- Leduc (CFR+, 500 iters): exploitability 9e-4, value -0.0856.
- Von Neumann poker (B = 2, 200-bin grid): closed form gives a = 1/9, b = 7/9, c = 5/9, value 1/9, exploitability 0.
  - Naive self-play: last iterate oscillates (exploitability ~0.01), average iterate converges (4e-4).
  - MMD (alpha = 0.02): last iterate converges to ~0.002 (a regularized equilibrium, so not exactly 0).
  - MMD picks a different optimal-looking P2 strategy: it calls ~1/3 of the time on middling hands instead of using the threshold rule.

## Step 3: method comparison (`poker_rl.py`, `03_compare.py`, `04_plot.py` -> `figs_compare.png`)
Laptop CPU, one process per run. Exploitability = NashConv/2. PPO variants: 3 seeds; others 1 seed.

| Method | Kuhn final | Leduc final | Leduc time |
|---|---|---|---|
| CFR+ | 0.0000 | 0.0003 | 160 s |
| MMD (tabular, alpha=0.01, step 0.5) | 0.0048 | 0.48 | 118 s |
| Deep CFR (60 iters) | 0.032 | 0.36 | 107 s |
| NFSP (300k / 1M episodes) | 0.23 | 0.65 | 958 s |
| PPO self-play (last / avg iterate) | 0.15 / 0.07 | 1.18 / 0.69 | ~150 s |
| PPO + magnet | 0.04 / 0.03 | 1.06 / 0.66 | ~150 s |
| PPO + opponent pool | 0.25 / 0.21 | 0.96 / 0.81 | ~150 s |
| PPO + pool + magnet | 0.13 / 0.07 | 1.16 / 0.69 | ~150 s |

Notes / to do:
- PPO on Leduc is untuned (lr, episodes per update, entropy, longer training) and its last iterate oscillates; Rudolph et al. (ICLR 2026) needed careful tuning. This is the first thing to fix, and a natural GPU job.
- NFSP on Kuhn gets worse after ~100k episodes with OpenSpiel's default hyperparameters; check against published NFSP curves.
- MMD's default step size in OpenSpiel (alpha / max|payoff|^2) is far too small; a sweep picked alpha=0.01, step 0.5. An annealed alpha should get closer to 0.

## Step 3b: PPO hyperparameter sweep on Leduc (`05_sweep.py --name leduc_ppo_A`, 2M games, 1 seed)
Grid: lr {1e-4, 3e-4, 1e-3} x entropy {0, 0.02} x episodes/update {256, 1024} x advantage normalization.
- Best last-iterate (mean of last 5 evals): 0.75 (lr 3e-4, no entropy, 256 episodes/update).
- Best average-iterate: 0.42 (lr 1e-4, entropy 0.02, 256 episodes/update, adv. norm).
- lr 1e-3 is clearly too high (last iterate 1.4-3.7). Untrained policy is ~2.2.
- Takeaway: tuning alone leaves PPO's last iterate oscillating well above Deep CFR (0.36) and MMD (0.48);
  averaging helps a lot. This motivates the magnet/pool sweep (next, with 3 seeds).

## Step 3c: magnet / opponent-pool sweep on Leduc (`leduc_ppo_B`, 2M games, 3 seeds)
Base PPO: lr 3e-4, no entropy, 256 episodes/update. Grid: magnet_coef {0, .05, .2, .5} x refresh {20, 100, 500} x pool {0, .5}.
- Plain PPO: last-5 exploitability 0.98 +- 0.34; with opponent pool 0.82 +- 0.14 (best; within noise).
- Every magnet setting was worse on the last iterate (1.04-2.13). Best average iterate: magnet 0.5, refresh 500, pool 0.5 -> 0.48.
- So the Kuhn gain from the magnet does NOT carry over to Leduc at this batch size. Seed-to-seed sd is large (up to 1.4),
  i.e. gradient noise from small batches (256 games/update) may dominate. Next: much larger batches (GPU/JAX),
  a fixed uniform magnet (true MMD) with annealed strength, and scaling the KL weight to Leduc's payoff range (up to 13 vs 2 in Kuhn).

## Step 5: JAX / GPU version
- `jax_poker.py`: Kuhn and Leduc in pure JAX. `test_jax_poker.py` checks against OpenSpiel on random games
  (1000 Kuhn + 3000 Leduc games, 15k decisions): observations, legal actions, players, payoffs all identical.
- `jax_ppo.py`: self-play PPO fully in JAX (rollouts + updates + pool + magnet), vmapped over seeds and
  hyperparameters; exact exploitability from OpenSpiel between chunks. Results in `results/jax/<name>.json`.
- Laptop checks: Kuhn (8 runs, 1024 games/update) reproduces the magnet gain (0.06 vs 0.26 without).
  Leduc with 16k games/update: seed-to-seed sd drops to 0.01-0.03 (vs 0.34 at 256 games/update), but 125
  updates is too few to converge (expl ~1.0). Laptop throughput ~50k Leduc games/s; long runs need the GPU.
- Cluster: `cluster/setup_gpu.sh`, `cluster/jax_gpu.sbatch` (see `cluster/README.md`).

## Step 6: von Neumann poker in JAX (sample-based PPO, `08_plot_vn.py` -> `figs_vn_methods.png`, `figs_vn_bets.png`)
4096 games/update, 1000 updates (4.1M games/run), 3 seeds. Exploitability last / average iterate:
PPO 0.015/0.013, +pool 0.029/0.022, +magnet 0.010/0.009, +magnet+pool 0.012/0.008.
Bet-size sweep (PPO+magnet): learned thresholds within ~0.01-0.02 of closed form for B in {0.5, 1, 2, 4},
e.g. B=1: (0.098, 0.708, 0.393) vs (0.1, 0.7, 0.4). Sample-based P2 learns the threshold rule (exact MMD picked a mixed one).

## Step 7: limit Hold'em, laptop scale (1M hands/variant, seed 0; `09_plot_holdem.py` -> `figs_holdem_training.png`)
- Every variant beats all fixed bots early (~100k hands), then degrades: at 1M hands all lose to always-raise
  (PPO -1670, magnet -1220, pool -502, magnet+pool -333 mbb/h) and plain PPO ~ breaks even vs random.
- Tournament (20k duplicate deals): always-raise +785 mean, PPO+pool +325, PPO+magnet +125, call -72,
  PPO+magnet+pool -86, PPO -323, random -754.
- Interpretation: self-play specializes against itself and becomes exploitable (cycling), visible here without exact BR.
  Pool helps most. Needs 3 seeds and longer runs on ORCD (`cluster/holdem_array.sbatch`).
