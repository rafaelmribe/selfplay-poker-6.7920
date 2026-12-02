# Reward-scale test of the magnet threshold (Leduc, 64k games/update, 100M games/run, 3 seeds)

Final = mean of the last 5 evaluations. Threshold λ*(cut) = smallest λ>0 whose mean last-iterate exploitability is <= cut (no magnet ≈ 1.2–1.8, magnet plateau ≈ 0.4–0.7); cuts (0.7, 0.8, 0.9).

## Raw reward scaling (no advantage normalization)

| c | λ=0 | λ=0.125 | λ=0.25 | λ=0.5 | λ=1 | λ=2 | λ=4 | λ=8 | λ*(0.8) |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 1.77 / 0.85 | 0.57 / 0.33 | 0.54 / 0.25 | 0.56 / 0.20 | 0.44 / 0.19 | 0.57 / 0.31 | 0.34 / 0.61 | 0.57 / 0.98 | 0.125 |
| 0.5 | 1.80 / 1.04 | 1.09 / 0.75 | 0.56 / 0.34 | 0.62 / 0.27 | 0.61 / 0.19 | 0.50 / 0.20 | 0.56 / 0.30 | 0.35 / 0.63 | 0.25 |
| 1 | 1.20 / 0.71 | 1.26 / 0.82 | 1.15 / 0.71 | 0.66 / 0.40 | 0.62 / 0.30 | 0.70 / 0.24 | 0.45 / 0.20 | 0.58 / 0.32 | 0.5 |
| 2 | 1.76 / 0.97 | 1.18 / 0.67 | 1.14 / 0.79 | 1.15 / 0.71 | 0.79 / 0.46 | 0.69 / 0.42 | 0.70 / 0.27 | 0.58 / 0.22 | 1 |
| 4 | 1.41 / 0.81 | 1.32 / 0.90 | 1.60 / 1.07 | 1.55 / 0.87 | 1.41 / 0.88 | 0.85 / 0.59 | 1.00 / 0.61 | 0.74 / 0.30 | 8 |

Cells: last-iterate / average-iterate exploitability.

Threshold λ*(cut) per c, and fitted slope of log λ* vs log c (H0 → 0, H_lin → 1, H_quad → 2). Values at the smallest grid λ are censored (true λ* may be lower) and excluded from the slope; nan = never reaches the cut.

| cut | c=0.25 | c=0.5 | c=1 | c=2 | c=4 | slope |
|---|---|---|---|---|---|---|
| 0.7 | 0.125 | 0.25 | 0.5 | 2 | nan | **1.50** |
| 0.8 | 0.125 | 0.25 | 0.5 | 1 | 8 | **1.60** |
| 0.9 | 0.125 | 0.25 | 0.5 | 1 | 2 | **1.00** |

Curve mismatch after rescaling the x-axis (half the mean |Δ log exploitability| between adjacent-c curves on their shared x-range; lower = the rescaling lines the curves up better):

| x-axis | last iterate | average iterate | overlapping pairs |
|---|---|---|---|
| H0: constant | 0.122 | 0.197 | 4/4 |
| H_lin: λ* ∝ c | 0.057 | 0.064 | 4/4 |
| H_quad: λ* ∝ c² | 0.073 | 0.103 | 4/4 |

## Advantage normalization (H0 predicts the curves coincide across c)

| c | arm | λ=0 | λ=0.125 | λ=0.25 | λ=0.5 | λ=1 | λ=2 | λ=4 | λ=8 | λ*(0.8) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | normalized | 1.39 / 0.87 | 0.61 / 0.33 | 0.56 / 0.27 | 0.65 / 0.23 | 0.49 / 0.20 | 0.55 / 0.36 | 0.38 / 0.72 | 0.70 / 1.12 | 0.125 |
| 1 | normalized | 1.18 / 0.70 | 0.89 / 0.49 | 1.03 / 0.56 | 0.82 / 0.28 | 0.57 / 0.21 | 0.67 / 0.37 | 0.39 / 0.73 | 0.71 / 1.13 | 1 |
| 4 | normalized | 1.66 / 0.80 | 0.93 / 0.60 | 1.34 / 0.68 | 0.90 / 0.44 | 0.75 / 0.32 | 0.82 / 0.39 | 0.39 / 0.75 | 0.72 / 1.15 | 1 |

## Learning-rate decay vs constant (5 seeds; final last / average exploitability)

| batch | λ | constant LR | linear decay to 0 |
|---|---|---|---|
| 16k | 0 | 1.72 / 1.04 | 1.89 / 1.52 |
| 16k | 1 | 0.77 / 0.42 | 0.51 / 0.38 |
| 64k | 0 | 1.41 / 0.93 | 1.82 / 1.12 |
| 64k | 1 | 0.69 / 0.34 | 0.46 / 0.30 |

## Reading (written by the monitor; re-running 18_plot_reward_scale.py overwrites this file)
- **The magnet threshold scales with the payoff scale, roughly linearly.** Plotted against λ/c, the curves line up best: mismatch 0.057 for the last iterate and 0.064 for the average iterate. The constant rescaling (H0) gives 0.122 and 0.197, and λ/c² (H_quad) gives 0.073 and 0.103. The threshold at cut 0.9 doubles exactly with c (0.125 → 0.25 → 0.5 → 1 → 2), slope 1.0. Stricter cuts give 1.5–1.6, pushed up by the noisy c=4 column. So H0 is clearly rejected, and H_lin, the Adam scale-invariance prediction, fits better than H_quad.
- **The penalty for too strong a magnet also scales with c.** Average-iterate exploitability is U-shaped in λ/c, best at λ/c ≈ 2–4 for every c. Beyond that the anchor is too stiff: at c = 0.25, λ = 8 gives 0.98.
- **Advantage normalization removes most of the c-dependence,** as H0 predicts for that trainer. At λ ≥ 2 the three normalized curves coincide almost exactly. At small λ, larger c is still worse. That is consistent with the invariance-breaking terms listed in the theory note: the value loss scales with c², and the shared gradient clipping.
- **Learning-rate decay is not a substitute for the anchor.** Without the magnet, decaying the LR makes the final policy worse (16k: 1.72 → 1.89; 64k: 1.41 → 1.82), because it freezes a policy that has already drifted. With the magnet, decay helps modestly (0.77 → 0.51; 0.69 → 0.46). The magnet is what stops the drift; decay only polishes.
- Caveats: 3 seeds for the reward-scale runs (5 for LR decay); one game (Leduc); one batch size (64k) for the scaling test; the threshold is operationally defined.

Figures: figs_reward_scale.png, figs_reward_scale_norm.png, figs_lrdecay.png.
