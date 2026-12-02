"""Leduc, ORCD H200 sweep: batch size x magnet x pool, 3 seeds, 100M games/run.
-> figs_leduc_gpu.png (exploitability curves) and a summary table printed to stdout."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BATCHES = [4096, 16384, 65536]
MAGNETS = [0.0, 0.2, 1.0]
COLOR = {0.0: "#257de0", 0.2: "#f47230", 1.0: "#00b894"}
LABEL = {0.0: "PPO (no magnet)", 0.2: "PPO + magnet 0.2", 1.0: "PPO + magnet 1.0"}
BASE = {"Deep CFR": 0.36, "MMD (tabular)": 0.48}  # from Step 3, one run each; CFR+ reaches 0.0003

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey="row")
summary = []
for j, b in enumerate(BATCHES):
    d = json.load(open(f"results/jax/leduc_final_b{b}.json"))
    x = np.array(d["x"]) / 1e6
    cfg = [(r["config"]["magnet_coef"], r["config"]["pool_prob"]) for r in d["runs"]]
    for i, key in enumerate(["expl", "expl_avg"]):
        ax = axes[i, j]
        Y = np.array(d[key])
        for m in MAGNETS:
            idx = [k for k, c in enumerate(cfg) if c == (m, 0.0)]
            ax.fill_between(x, Y[idx].min(0), Y[idx].max(0), color=COLOR[m], alpha=0.15, lw=0)
            ax.plot(x, Y[idx].mean(0), color=COLOR[m], lw=2, label=LABEL[m])
        for (name, v), ls in zip(BASE.items(), ["--", ":"]):
            ax.axhline(v, color="#888888", lw=1, ls=ls, label=name)
        ax.set_xscale("log")
        ax.grid(color="#e6e6e6", lw=0.6)
        if i == 0:
            ax.set_title(f"{b:,} games per update")
        else:
            ax.set_xlabel("self-play games per run (millions)")
    for m in MAGNETS:
        for p in (0.0, 0.5):
            idx = [k for k, c in enumerate(cfg) if c == (m, p)]
            E, A = np.array(d["expl"])[idx], np.array(d["expl_avg"])[idx]
            summary.append((b, m, p, E.mean(0).min(), E[:, -5:].mean(), E[:, -5:].mean(1).std(), A[:, -1].mean()))
axes[0, 0].set_ylabel("exploitability, last iterate\n(chips/hand)")
axes[1, 0].set_ylabel("exploitability, average iterate\n(chips/hand)")
axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("Leduc Hold'em: self-play PPO with and without a magnet (no opponent pool; mean and range over 3 seeds)",
             fontsize=11, color="#333333")
plt.tight_layout()
plt.savefig("../figures/figs_leduc_gpu.png", dpi=150)
print("saved figs_leduc_gpu.png\n")
print("batch  magnet pool | best last-iter (mean curve) | final last-iter (last 5 evals, sd over seeds) | final avg-iter")
for b, m, p, best, fin, sd, av in summary:
    print(f"{b:6d}  {m:4.1f}  {p:3.1f} | {best:5.2f} | {fin:5.2f} ({sd:.2f}) | {av:5.2f}")
