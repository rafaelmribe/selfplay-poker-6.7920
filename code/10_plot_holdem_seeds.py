"""Hold'em, 3 seeds x 4 variants (ORCD, 20M hands): win rate vs. fixed bots over training, plus the
round-robin tournament summarized per variant. -> figs_holdem_seeds.png, prints a summary table."""
import glob
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ["ppo", "ppo_pool", "ppo_magnet", "ppo_pool_magnet"]
LABEL = {"ppo": "PPO", "ppo_pool": "PPO + pool", "ppo_magnet": "PPO + magnet", "ppo_pool_magnet": "PPO + pool + magnet"}
COLOR = {"ppo": "#257de0", "ppo_pool": "#f47230", "ppo_magnet": "#00b894", "ppo_pool_magnet": "#f2a600"}
BOTS = [("vs_random", "random bot"), ("vs_call", "always-call bot"), ("vs_raise", "always-raise bot")]

runs = {v: [json.load(open(f)) for f in sorted(glob.glob(f"results/holdem/{v}__s*.json"))] for v in VARIANTS}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(1, 4, figsize=(19, 4.2), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
for ax, (k, name) in zip(axes, BOTS):
    for v in VARIANTS:
        x = np.array(runs[v][0]["x"]) / 1e6
        Y = np.array([r[k] for r in runs[v]])
        for y in Y:
            ax.plot(x, y, color=COLOR[v], lw=0.8, alpha=0.35)
        ax.plot(x, Y.mean(0), color=COLOR[v], lw=2, label=LABEL[v])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set(title=f"vs. {name}", xlabel="self-play hands (millions)")
axes[0].set_ylabel("mbb/hand (duplicate, 2,000 deals)")
axes[0].legend(fontsize=8, frameon=False)

# tournament: each variant's mean score over all opponents, one dot per seed
t = json.load(open("results/holdem/tournament.json"))
names, T = t["names"], np.array(t["table"])
score = dict(zip(names, T.mean(1)))
ax = axes[3]
for i, v in enumerate(VARIANTS):
    s = [score[n] for n in names if re.fullmatch(rf"{v}__s\d", n)]
    ax.scatter([s_ for s_ in s], [i] * len(s), color=COLOR[v], s=60, zorder=3, edgecolor="white", lw=1.5)
    ax.plot([np.mean(s)] * 2, [i - 0.25, i + 0.25], color="#444444", lw=1.5)
for j, (b, lab) in enumerate([("raise", "always-raise"), ("call", "always-call"), ("random", "random")]):
    ax.axvline(score[b], color="#bbbbbb", lw=0.8, ls="--")
    ax.text(score[b], 3.55 + 0.0 * j, lab, rotation=90, fontsize=7, color="#666666", ha="right", va="top")
ax.set_yticks(range(4), [LABEL[v] for v in VARIANTS])
ax.set(title="Round-robin (20k duplicate deals)", xlabel="mean mbb/hand vs. all 14 opponents", ylim=(-0.6, 3.6))
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
plt.tight_layout()
plt.savefig("../figures/figs_holdem_seeds.png", dpi=150)
print("saved figs_holdem_seeds.png\n")

print(f"{'variant':22s} {'vs_raise first->min->final (mean of 3 seeds)':46s} tournament mean (seeds)")
for v in VARIANTS:
    Y = np.array([r["vs_raise"] for r in runs[v]]).mean(0)
    s = [score[n] for n in names if re.fullmatch(rf"{v}__s\d", n)]
    print(f"{LABEL[v]:22s} {Y[0]:7.0f} -> {Y.min():7.0f} -> {Y[-1]:7.0f}{'':22s} {np.mean(s):6.0f}  {[round(x) for x in s]}")
print({b: round(score[b]) for b in ["raise", "call", "random"]})
