"""Reward-scale test of the magnet threshold (see ../theory/threshold_theory.tex) + LR-decay check of the drift.
Leduc, 64k games/update, 100M games/run. Learner sees returns x c; exploitability is always in true units.
Hypotheses for the magnet threshold lambda*(c):  H_lin: lambda* ~ c (Adam scale invariance),
H_quad: lambda* ~ c^2 (MMD stability bound eta R^2/2), H0: constant (advantage normalization).
Reads results/jax/rs_c*_b65536.json, rsnorm_c*_b65536.json, lrdecay_b*.json
-> figs_reward_scale.png, figs_reward_scale_norm.png, figs_lrdecay.png, results/jax/reward_scale_summary.md"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

TAIL = 5          # "final" = mean over the last 5 evaluations (last ~8% of training) to damp eval noise
CUTS = (0.7, 0.8, 0.9)   # operational threshold: smallest lambda>0 whose mean last-iterate exploitability <= cut
                         # (no magnet sits at ~1.2-1.8, the magnet plateau at ~0.4-0.7; report all three cuts)
SEQ = ["#a6bddb", "#74a9cf", "#3690c0", "#0570b0", "#034e7b"]   # one hue, light -> dark = small -> large c
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "font.size": 9})


def load(path, keys):
    d = json.load(open(path))
    E, A = np.array(d["expl"]), np.array(d["expl_avg"])
    groups = {}
    for i, r in enumerate(d["runs"]):
        groups.setdefault(tuple(r["config"][k] for k in keys), []).append(i)
    return d, E, A, groups


def final_by_lambda(path):
    _, E, A, g = load(path, ["magnet_coef"])
    lams = sorted(k[0] for k in g)
    last = np.array([E[g[(l,)], -TAIL:].mean(1) for l in lams])    # [lambda, seed]
    avg = np.array([A[g[(l,)], -TAIL:].mean(1) for l in lams])
    return np.array(lams), last, avg


def threshold(lams, last, cut=0.8):
    m = last.mean(1)
    ok = np.where((lams > 0) & (m <= cut))[0]
    return lams[ok[0]] if len(ok) else np.nan


def files(prefix):
    out = {}
    for f in glob.glob(f"results/jax/{prefix}_c*_b65536.json"):
        out[float(re.search(r"_c([\d.]+)_", f).group(1))] = f
    return dict(sorted(out.items()))


summary = ["# Reward-scale test of the magnet threshold (Leduc, 64k games/update, 100M games/run, 3 seeds)", "",
           f"Final = mean of the last {TAIL} evaluations. Threshold λ*(cut) = smallest λ>0 whose mean last-iterate "
           f"exploitability is <= cut (no magnet ≈ 1.2–1.8, magnet plateau ≈ 0.4–0.7); cuts {CUTS}.", ""]

# ---------- Figure 1: raw reward scaling, three candidate x-axes ----------
raw = files("rs")
data = {c: final_by_lambda(f) for c, f in raw.items()}
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
xforms = [("$\\lambda$", lambda l, c: l, "H0: constant"),
          ("$\\lambda / c$", lambda l, c: l / c, "H_lin: $\\lambda^*\\propto c$"),
          ("$\\lambda / c^2$", lambda l, c: l / c ** 2, "H_quad: $\\lambda^*\\propto c^2$")]
spread = {}
for j, (xl, fx, hname) in enumerate(xforms):
    curves, curves_avg = [], []
    for k, (c, (lams, last, avg)) in enumerate(data.items()):
        pos = lams > 0
        for i, Y in enumerate([last, avg]):
            ax = axes[i, j]
            x = fx(lams[pos], c)
            ax.plot(x, Y[pos].mean(1), color=SEQ[k], lw=2, marker="o", ms=4, label=f"c = {c:g}")
            ax.axhline(Y[~pos].mean(), color=SEQ[k], lw=1, ls=":", alpha=0.8)
        curves.append((np.log(fx(lams[pos], c)), np.log(last[pos].mean(1))))
        curves_avg.append((np.log(fx(lams[pos], c)), np.log(avg[pos].mean(1))))
    # collapse quality: for each adjacent pair of c, std of log exploitability on their shared log-x range
    # (lower = curves line up better); averaged over pairs that overlap. Last and average iterate separately.
    def pair_spread(cvs):
        vals = []
        for a, b in zip(cvs, cvs[1:]):
            lo, hi = max(a[0].min(), b[0].min()), min(a[0].max(), b[0].max())
            if hi - lo > 0.5:
                g = np.linspace(lo, hi, 15)
                vals.append(np.mean(np.abs(np.interp(g, *a) - np.interp(g, *b))) / 2)
        return (float(np.mean(vals)) if vals else np.nan), len(vals)
    spread[hname] = pair_spread(curves) + pair_spread(curves_avg)
    axes[0, j].set_title(f"x = {xl}   ({hname})\nmismatch: last {spread[hname][0]:.2f}, avg {spread[hname][2]:.2f}",
                         fontsize=9)
    for i in range(2):
        axes[i, j].set_xscale("log")
        axes[i, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[i, j].grid(color="#e6e6e6", lw=0.6)
        axes[1, j].set_xlabel(f"magnet strength, {xl}")
axes[0, 0].set_ylabel("last-iterate exploitability")
axes[1, 0].set_ylabel("average-iterate exploitability")
axes[0, 0].legend(frameon=False, fontsize=8, title="reward scale", title_fontsize=8)
axes[1, 0].text(0.02, 0.03, "dotted: no magnet ($\\lambda=0$)", transform=axes[1, 0].transAxes, fontsize=7.5,
                color="#666666")
fig.suptitle("If the curves line up in a column, that rescaling is the right law for the magnet threshold",
             fontsize=10, color="#333333")
plt.tight_layout()
plt.savefig("../figures/figs_reward_scale.png", dpi=170)

ths, slopes = {}, {}
for cut in CUTS:
    t = {c: threshold(l, la, cut) for c, (l, la, _) in data.items()}
    lmin = min(l for l in data[next(iter(data))][0] if l > 0)     # λ* at the smallest grid value is censored
    cs = np.array([c for c in t if np.isfinite(t[c]) and t[c] > lmin])
    ths[cut] = t
    slopes[cut] = np.polyfit(np.log(cs), np.log([t[c] for c in cs]), 1)[0] if len(cs) > 2 else np.nan
summary += ["## Raw reward scaling (no advantage normalization)", "",
            "| c | " + " | ".join(f"λ={l:g}" for l in data[next(iter(data))][0]) + " | λ* |",
            "|---|" + "---|" * (len(data[next(iter(data))][0]) + 1)]
summary[-2] = summary[-2].replace(" λ* |", " λ*(0.8) |")
for c, (lams, last, avg) in data.items():
    summary.append(f"| {c:g} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in zip(last.mean(1), avg.mean(1)))
                   + f" | {ths[0.8][c]:g} |")
summary += ["", "Cells: last-iterate / average-iterate exploitability.", "",
            "Threshold λ*(cut) per c, and fitted slope of log λ* vs log c (H0 → 0, H_lin → 1, H_quad → 2). "
            "Values at the smallest grid λ are censored (true λ* may be lower) and excluded from the slope; "
            "nan = never reaches the cut.", "",
            "| cut | " + " | ".join(f"c={c:g}" for c in data) + " | slope |", "|---|" + "---|" * (len(data) + 1)]
summary += [f"| {cut} | " + " | ".join(f"{ths[cut][c]:g}" for c in data) + f" | **{slopes[cut]:.2f}** |"
            for cut in CUTS]
summary += ["",
            "Curve mismatch after rescaling the x-axis (half the mean |Δ log exploitability| between adjacent-c curves on "
            "their shared x-range; lower = the rescaling lines the curves up better):", "",
            "| x-axis | last iterate | average iterate | overlapping pairs |", "|---|---|---|---|"]
plain = lambda h: h.replace("$\\lambda^*\\propto c$", "λ* ∝ c").replace("$\\lambda^*\\propto c^2$", "λ* ∝ c²")
summary += [f"| {plain(h)} | {v[0]:.3f} | {v[2]:.3f} | {v[1]}/{len(data) - 1} |" for h, v in spread.items()] + [""]

# ---------- Figure 2: advantage normalization ----------
norm = files("rsnorm")
if norm:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    idx = {c: k for k, c in enumerate(raw)} if raw else {}
    summary += ["## Advantage normalization (H0 predicts the curves coincide across c)", "",
                "| c | arm | " + " | ".join(f"λ={l:g}" for l in final_by_lambda(next(iter(norm.values())))[0])
                + " | λ*(0.8) |", "|---|---|" + "---|" * 9]
    for c, f in norm.items():
        lams, last, avg = final_by_lambda(f)
        pos = lams > 0
        col = SEQ[idx.get(c, 2)]
        for ax, Y in zip(axes, [last, avg]):
            ax.plot(lams[pos], Y[pos].mean(1), color=col, lw=2, marker="o", ms=4, label=f"c = {c:g}, normalized")
            if c in data:
                l2, la2, av2 = data[c]
                ax.plot(l2[l2 > 0], (la2 if Y is last else av2)[l2 > 0].mean(1), color=col, lw=1.2, ls="--",
                        label=f"c = {c:g}, raw")
        summary.append(f"| {c:g} | normalized | " + " | ".join(f"{a:.2f} / {b:.2f}"
                       for a, b in zip(last.mean(1), avg.mean(1))) + f" | {threshold(lams, last, 0.8):g} |")
    for ax, t in zip(axes, ["last iterate", "average iterate"]):
        ax.set(xscale="log", xlabel="magnet strength $\\lambda$", title=t)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("exploitability")
    axes[1].legend(frameon=False, fontsize=7.5)
    plt.tight_layout()
    plt.savefig("../figures/figs_reward_scale_norm.png", dpi=170)
    summary.append("")

# ---------- Figure 3: LR decay vs constant ----------
lrd = sorted(glob.glob("results/jax/lrdecay_b*.json"))
if lrd:
    fig, axes = plt.subplots(1, len(lrd), figsize=(5.2 * len(lrd), 3.8), sharey=True, squeeze=False)
    summary += ["## Learning-rate decay vs constant (5 seeds; final last / average exploitability)", "",
                "| batch | λ | constant LR | linear decay to 0 |", "|---|---|---|---|"]
    style = {(0, 0): ("#c0392b", "-"), (0, 1): ("#c0392b", "--"), (1.0, 0): ("#0570b0", "-"), (1.0, 1): ("#0570b0", "--")}
    for ax, f in zip(axes[0], lrd):
        d, E, A, g = load(f, ["magnet_coef", "lr_decay"])
        x = np.array(d["x"]) / 1e6
        b = re.search(r"_b(\d+)", f).group(1)
        for key in sorted(g):
            col, ls = style.get((float(key[0]) if key[0] else 0, int(key[1])), ("#777777", "-"))
            m = E[g[key]].mean(0)
            ax.plot(x, m, color=col, ls=ls, lw=1.8,
                    label=f"λ={key[0]:g}, {'LR decay' if key[1] else 'constant LR'}")
            ax.fill_between(x, E[g[key]].min(0), E[g[key]].max(0), color=col, alpha=0.08, lw=0)
        for lam in sorted({k[0] for k in g}):
            cells = []
            for dec in (0, 1):
                ix = g.get((lam, dec), [])
                cells.append(f"{E[ix, -TAIL:].mean():.2f} / {A[ix, -TAIL:].mean():.2f}" if ix else "–")
            summary.append(f"| {int(b) // 1024}k | {lam:g} | {cells[0]} | {cells[1]} |")
        ax.set(title=f"{int(b) // 1024}k games/update", xlabel="games per run (millions)")
        ax.grid(color="#e6e6e6", lw=0.6)
    axes[0, 0].set_ylabel("last-iterate exploitability")
    axes[0, -1].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig("../figures/figs_lrdecay.png", dpi=170)
    summary.append("")

os.makedirs("results/jax", exist_ok=True)
open("results/jax/reward_scale_summary.md", "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
