"""Leduc magnet-strength sweep (ORCD H200, 5 seeds, 100M games/run, no pool) -> figs_magnet_sweep.png.
Final exploitability vs magnet strength for two batch sizes; 0.2 comes from the earlier 3-seed sweep."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BATCH = {16384: "#f47230", 65536: "#257de0"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})


def final_by_config(path, key_filter=None):
    d = json.load(open(path))
    E, A = np.array(d["expl"]), np.array(d["expl_avg"])
    out = {}
    for i, r in enumerate(d["runs"]):
        c = r["config"]
        if key_filter and not key_filter(c):
            continue
        out.setdefault(float(c["magnet_coef"]), []).append((E[i, -5:].mean(), A[i, -1]))
    return {m: np.array(v) for m, v in out.items()}


fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=False)
pos = {0.0: 0, 0.2: 1, 0.5: 2, 1.0: 3, 2.0: 4, 5.0: 5}
print("batch  magnet  n | last-iterate mean (sd) | average-iterate mean (sd)")
for b, col in BATCH.items():
    sweep = final_by_config(f"results/jax/leduc_magnet_b{b}.json")
    old = final_by_config(f"results/jax/leduc_final_b{b}.json", lambda c: c["pool_prob"] == 0 and c["magnet_coef"] == 0.2)
    allm = {**sweep, **old}
    for k, ax in enumerate(axes):
        ms = sorted(allm)
        xs = np.array([pos[m] for m in ms]) + (0.08 if b == 65536 else -0.08)
        means = [allm[m][:, k].mean() for m in ms]
        ax.plot(xs, means, color=col, lw=2, marker="o", ms=7, label=f"{b:,} games/update", zorder=3)
        for x, m in zip(xs, ms):
            ax.scatter([x] * len(allm[m]), allm[m][:, k], color=col, s=14, alpha=0.4, zorder=2,
                       marker="s" if m == 0.2 else "o")
    for m in sorted(allm):
        v = allm[m]
        print(f"{b:6d}  {m:5.1f}  {len(v)} | {v[:, 0].mean():.2f} ({v[:, 0].std():.2f}) | {v[:, 1].mean():.2f} ({v[:, 1].std():.2f})")
for ax, t in zip(axes, ["last iterate (mean of last 5 evaluations)", "average iterate (end of training)"]):
    ax.axhline(0.36, color="#888888", lw=1, ls="--")
    ax.axhline(0.48, color="#888888", lw=1, ls=":")
    ax.text(5.35, 0.36, "Deep CFR", fontsize=7, color="#666666", va="center")
    ax.text(5.35, 0.48, "MMD", fontsize=7, color="#666666", va="center")
    ax.set_xticks(list(pos.values()), ["0\n(plain)", "0.2*", "0.5", "1", "2", "5"])
    ax.set(title=f"Leduc exploitability, {t}", xlabel="magnet strength λ", xlim=(-0.4, 5.9), ylim=(0, None))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
axes[0].set_ylabel("chips/hand (lower is better)")
axes[0].legend(fontsize=8, frameon=False)
fig.text(0.01, 0.01, "Dots = individual seeds (5 per setting; *λ = 0.2 from the earlier 3-seed sweep). "
         "100M self-play games per run, no opponent pool.", fontsize=7, color="#666666")
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig("../figures/figs_magnet_sweep.png", dpi=150)
print("saved figs_magnet_sweep.png")
