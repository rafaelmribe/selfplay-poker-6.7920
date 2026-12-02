# Hold'em fix experiment — all 24 agents (8 variants x 3 seeds)

Source: `13_holdem_robust.py --deals 10000` (duplicate format), `results/holdem/robust_10000.json`, `figs_holdem_robust.png`.
mbb/hand vs each bot, mean over seeds. Held-out bots (never trained against): raise_pre, bet_flop, raise_late, aggro70.

| variant | call | raise | random | raise_pre | bet_flop | raise_late | aggro70 | held-out mean |
|---|---|---|---|---|---|---|---|---|
| PPO | 136 | -1612 | 547 | -141 | -456 | -1054 | -1044 | -674 |
| PPO + pool | 267 | -1117 | 649 | 318 | 118 | -622 | -916 | -275 |
| PPO + magnet 0.2 | 83 | -804 | 559 | -278 | -699 | -771 | -773 | -630 |
| PPO + pool + magnet 0.2 | 218 | -770 | 610 | 207 | 153 | -844 | -733 | -304 |
| PPO + magnet 1.0 | 334 | -799 | 289 | 78 | -325 | -598 | -637 | -371 |
| PPO + pool + magnet 1.0 | 126 | -454 | 2052 | 125 | -0 | -290 | -329 | -124 |
| PPO + bots in pool | 679 | -58 | 215 | 234 | 92 | -1209 | -646 | -382 |
| **PPO + bots + magnet 1.0** | **769** | **231** | 343 | **401** | **287** | **-186** | **35** | **+134** |

## Reading
- Only **bots + magnet 1.0** beats always-raise (+231) and is net positive against the held-out bots (+134 mean; 3 of 4 positive, raise_late about -186).
- Bots alone fix the always-raise leak they trained against (-58) but do **not** generalize: they still lose 1209 to raise_late and 646 to aggro70. Adding the magnet is what makes the fix transfer to bots never seen in training. This fits the thesis that self-play needs an anchor: the exploiters supply the missing opponents, and the magnet keeps the policy from drifting into a new leak.
- A stronger magnet alone (1.0 vs 0.2) helps somewhat (held-out -371 vs -630) but still loses heavily to aggression.
- Caveats: 3 seeds; one fixed-strategy bot family; the held-out bots are all "never fold" aggressors, so this measures robustness to aggression, not general strength.

- Pool + magnet 1.0 is second best on held-out (-124) but wins mainly by calling everything (huge +2052 vs random, folds only 7% facing a raise); it still loses to always-raise (-454).

## Fold diagnostic (24 agents; `11_holdem_folds.py`, `figs_holdem_folds_compact.png`)
Facing always-raise. Mean over seeds. "Folds ahead" = share of actual folds with showdown equity > 50% (nan = a seed never folded).

| variant | seeds | P(fold) | P(fold \| eq>50%) | P(fold \| eq<25%) | folds ahead |
|---|---|---|---|---|---|
| ppo | 3 | 0.22 | 0.16 | 0.32 | 0.37 |
| ppo_pool | 3 | 0.19 | 0.11 | 0.33 | 0.31 |
| ppo_magnet (0.2) | 3 | 0.16 | 0.14 | 0.18 | 0.44 |
| ppo_pool_magnet (0.2) | 3 | 0.17 | 0.09 | 0.30 | 0.30 |
| ppo_magnet1 | 3 | 0.12 | 0.10 | 0.16 | nan |
| ppo_pool_magnet1 | 3 | 0.07 | 0.04 | 0.14 | 0.33 |
| ppo_bots | 3 | 0.21 | 0.11 | 0.37 | 0.29 |
| ppo_bots_magnet1 | 3 | 0.15 | 0.07 | 0.23 | 0.25 |

Reading: the magnet-1.0 variants without bots mostly stop folding (flat curve, about 0.1–0.2 everywhere). That fixes the leak by becoming a calling station, not by reading hand strength. bots + magnet 1.0 has the clearest strength-dependent curve (folds about 0.3 of weak hands and 0.03 of the strongest) and the fewest folds while ahead. No variant comes close to the "sensible vs. a maniac" step (fold everything below 25%, nothing above), so hand-reading is still weak.
