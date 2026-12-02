"""Slide-sized version of the reward-scale result (data from 18_plot_reward_scale.py's inputs).
Learner's rewards multiplied by c; exploitability in true units. Against lambda the curves fan out; against lambda/c
they line up, i.e. the magnet strength needed is proportional to the payoff scale.
-> figs_scale_collapse.png (average iterate, 1x2, lightning slide), figs_scale_collapse_2x2.png (last + average)"""
import glob
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

TAIL = 5
SEQ = ["#a6bddb", "#74a9cf", "#3690c0", "#0570b0", "#034e7b"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "font.size": 10})

data = {}
for f in glob.glob("results/jax/rs_c*_b65536.json"):
    c = float(re.search(r"_c([\d.]+)_", f).group(1))
    d = json.load(open(f))
    E, A = np.array(d["expl"]), np.array(d["expl_avg"])
    g = {}
    for i, r in enumerate(d["runs"]):
        g.setdefault(r["config"]["magnet_coef"], []).append(i)
    lams = np.array(sorted(g))
    data[c] = (lams, np.array([E[g[l], -TAIL:].mean() for l in lams]), np.array([A[g[l], -TAIL:].mean() for l in lams]))
data = dict(sorted(data.items()))


def panel(ax, which, scaled):
    for k, (c, (lams, last, avg)) in enumerate(data.items()):
        y = last if which == "last" else avg
        pos = lams > 0
        x = lams[pos] / c if scaled else lams[pos]
        ax.plot(x, y[pos], color=SEQ[k], lw=2, marker="o", ms=4, label=f"c = {c:g}")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_xlabel("magnet strength  $\\lambda / c$" if scaled else "magnet strength  $\\lambda$")


# 1x2, average iterate (lightning slide)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
panel(axes[0], "avg", False); panel(axes[1], "avg", True)
axes[0].set_title("raw: curves fan out with $c$", fontsize=10, color="#333333")
axes[1].set_title("rescaled by $c$: curves line up", fontsize=10, color="#333333")
axes[0].set_ylabel("exploitability (chips/hand)")
nomag = np.mean([v[2][v[0] == 0][0] for v in data.values()])
for ax in axes:
    ax.axhline(nomag, color="#999999", lw=1, ls=":")
axes[0].text(0.14, nomag + 0.03, "no magnet (mean over $c$)", fontsize=8, color="#777777")
axes[1].legend(frameon=False, fontsize=8, title="reward scale", title_fontsize=8, loc="upper center")
plt.tight_layout()
plt.savefig("../figures/figs_scale_collapse.png", dpi=200)

# 2x2, last + average iterate (appendix)
fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharey="row")
for i, w in enumerate(["last", "avg"]):
    panel(axes[i, 0], w, False); panel(axes[i, 1], w, True)
    for ax in axes[i]:
        ax.axhline(np.mean([v[1 if w == "last" else 2][v[0] == 0][0] for v in data.values()]),
                   color="#999999", lw=1, ls=":")
axes[0, 0].set_ylabel("last iterate"); axes[1, 0].set_ylabel("average iterate")
axes[0, 0].set_title("against $\\lambda$", fontsize=10); axes[0, 1].set_title("against $\\lambda / c$", fontsize=10)
for ax in axes[0]:
    ax.set_xlabel("")
axes[0, 1].legend(frameon=False, fontsize=8, title="reward scale", title_fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig("../figures/figs_scale_collapse_2x2.png", dpi=200)
print("saved figs_scale_collapse.png, figs_scale_collapse_2x2.png")
