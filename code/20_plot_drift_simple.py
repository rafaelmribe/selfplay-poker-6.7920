"""Lightning-slide version of the Leduc drift result: one panel, 16k games/update, last iterate,
plain PPO vs PPO + magnet 1.0 (mean and range over 3 seeds). -> figs_drift_simple.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("results/jax/leduc_final_b16384.json"))
x = np.array(d["x"]) / 1e6
cfg = [(r["config"]["magnet_coef"], r["config"]["pool_prob"]) for r in d["runs"]]
Y = np.array(d["expl"])
SER = [(0.0, "#D9622B", "plain self-play PPO"), (1.0, "#2B6CB0", "PPO + anchor (λ = 1)")]

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA0A6", "axes.labelcolor": "#3D4452",
                     "xtick.color": "#5F6670", "ytick.color": "#5F6670"})
fig, ax = plt.subplots(figsize=(9, 5.2))
for m, col, lab in SER:
    idx = [k for k, c in enumerate(cfg) if c == (m, 0.0)]
    ax.fill_between(x, Y[idx].min(0), Y[idx].max(0), color=col, alpha=0.15, lw=0)
    ax.plot(x, Y[idx].mean(0), color=col, lw=2.5, label=lab)
    ax.text(x[-1] * 1.04, Y[idx].mean(0)[-5:].mean(), lab.split(" (")[0].replace("plain self-play ", ""),
            color=col, va="center", fontsize=14, fontweight="bold")
ax.axhline(0.36, color="#7A7F87", lw=1.2, ls="--")
ax.text(x[0] * 1.05, 0.12, "Deep CFR reference (0.36)", color="#5F6670", fontsize=12)
ax.set_xscale("log")
ax.set_xlim(x[0], x[-1] * 1.9)
ax.set_ylim(0, None)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
ax.xaxis.set_major_formatter(FixedFormatter(["2", "5", "10", "20", "50", "100"]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.grid(color="#E6E6E6", lw=0.7)
ax.set_xlabel("self-play games played (millions)")
ax.set_ylabel("exploitability (chips/hand)\nlower = closer to Nash")
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("../figures/figs_drift_simple.png", dpi=200)
print("saved")
