"""Compact one-panel version of the Hold'em fold-rate diagnostic for slides (all streets pooled).
Reads results/holdem/folds.json (from 11_holdem_folds.py) -> figs_holdem_folds_compact.png"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ["ppo", "ppo_pool", "ppo_magnet", "ppo_pool_magnet", "ppo_magnet1", "ppo_pool_magnet1", "ppo_bots", "ppo_bots_magnet1"]
LABEL = {"ppo": "PPO", "ppo_pool": "PPO + pool", "ppo_magnet": "PPO + magnet 0.2",
         "ppo_pool_magnet": "PPO + pool + magnet 0.2", "ppo_magnet1": "PPO + magnet 1.0",
         "ppo_pool_magnet1": "PPO + pool + magnet 1.0", "ppo_bots": "PPO + bots in pool",
         "ppo_bots_magnet1": "PPO + bots + magnet 1.0"}
COLOR = {"ppo": "#257de0", "ppo_pool": "#f47230", "ppo_magnet": "#00b894", "ppo_pool_magnet": "#f2a600",
         "ppo_magnet1": "#8e44ad", "ppo_pool_magnet1": "#c0392b", "ppo_bots": "#7f8c8d", "ppo_bots_magnet1": "#111111"}
BINS = np.linspace(0, 1, 11)
out = json.load(open("results/holdem/folds.json"))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(figsize=(5.2, 4))
centers = (BINS[:-1] + BINS[1:]) / 2
for v in VARIANTS:
    curves = []
    names = [n for n in out if re.fullmatch(rf"{v}__s\d", n)]
    if not names:
        continue
    for n in [n for n in out if re.fullmatch(rf"{v}__s\d", n)]:
        eq, pf = np.array(out[n]["equity"]), np.array(out[n]["p_fold"])
        idx = np.digitize(eq, BINS[1:-1])
        curves.append([pf[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)])
    ax.plot(centers, np.nanmean(curves, 0), color=COLOR[v], lw=2, marker="o", ms=5, label=LABEL[v])
ax.plot([0, 0.25, 0.25, 1], [1, 1, 0, 0], color="#222222", lw=1.5, ls="--", label="sensible vs. a maniac")
ax.axvspan(0.25, 1, color="#eeeeee", zorder=0)
ax.text(0.62, 0.9, "folding here\nloses money", fontsize=9, color="#666666", ha="center")
ax.set(xlabel="chance of winning at showdown", ylabel="P(fold) when facing a raise", xlim=(0, 1), ylim=(0, 1.02))
ax.grid(color="#e6e6e6", lw=0.6)
ax.legend(fontsize=8, frameon=False, loc="center right")
plt.tight_layout()
plt.savefig("../figures/figs_holdem_folds_compact.png", dpi=200)
print("saved figs_holdem_folds_compact.png")
