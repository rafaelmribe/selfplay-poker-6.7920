"""Figures for the JAX von Neumann poker experiments (results/jax/vn_*.json).

figs_vn_methods.png : exploitability curves per method + learned P(bet|x), P(call|y) vs. closed form
figs_vn_bets.png    : learned thresholds a, b, c vs. bet size B, against the closed form
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N = 1000
HANDS = (np.arange(N) + 0.5) / N


def closed_form(B):
    d = (B + 1) * (B + 4)
    return B / d, (B * B + 4 * B + 2) / d, B * (B + 3) / d


def label(cfg):
    parts = []
    if cfg.get("magnet_coef", 0) > 0:
        parts.append("magnet")
    if cfg.get("pool_prob", 0) > 0:
        parts.append("pool")
    return "PPO + " + " + ".join(parts) if parts else "PPO"


def thresholds(p_bet, q_call):
    """a: first hand where P1 stops bluffing, b: where value betting starts, c: where P2 starts calling."""
    below = p_bet < 0.5
    mid = np.where(below)[0]
    a = HANDS[mid[0]] if len(mid) else np.nan
    b = HANDS[mid[-1]] if len(mid) else np.nan
    calls = np.where(q_call >= 0.5)[0]
    c = HANDS[calls[0]] if len(calls) else np.nan
    return a, b, c


def plot_methods(path="results/jax/vn_methods.json"):
    r = json.load(open(path))
    B = 2.0
    a, b, c = closed_form(B)
    groups = {}
    for i, run in enumerate(r["runs"]):
        groups.setdefault(label(run["config"]), []).append(i)
    x = np.array(r["x"]) / 1e6
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    colors = dict(zip(groups, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    print("von Neumann poker (B=2), final exploitability: last iterate | average iterate (mean over seeds)")
    for name, idx in groups.items():
        e = np.array([r["expl"][i] for i in idx])
        ea = np.array([r["expl_avg"][i] for i in idx])
        ax[0].plot(x, e.mean(0), color=colors[name], label=name)
        ax[0].fill_between(x, e.min(0), e.max(0), color=colors[name], alpha=0.15)
        ax[0].plot(x, ea.mean(0), "--", color=colors[name], lw=1)
        print(f"  {name:20s} {e[:, -5:].mean():.4f} | {ea[:, -1].mean():.4f}")
        probs = np.array(r["final_probs"])[idx[0]]
        ax[1].plot(HANDS, probs[:N, 1], color=colors[name], label=name, alpha=0.8)
        ax[2].plot(HANDS, probs[N:, 1], color=colors[name], label=name, alpha=0.8)
    ax[0].set(yscale="log", xlabel="games per run (millions)", ylabel="exploitability",
              title="Convergence (solid: last iterate, dashed: average)")
    ax[0].legend(fontsize=8)
    eq_p = ((HANDS < a) | (HANDS > b)).astype(float)
    eq_q = (HANDS > c).astype(float)
    ax[1].plot(HANDS, eq_p, "k", lw=2, label="equilibrium")
    ax[1].set(xlabel="P1 hand x", ylabel="P(bet)", title=f"P1: bluff below {a:.3f}, value-bet above {b:.3f}")
    ax[2].plot(HANDS, eq_q, "k", lw=2, label="admissible equilibrium")
    ax[2].set(xlabel="P2 hand y", ylabel="P(call)", title=f"P2: call above {c:.3f} (seed 0 shown)")
    ax[1].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("../figures/figs_vn_methods.png", dpi=150)
    print("saved figs_vn_methods.png")


def plot_bets():
    files = sorted(glob.glob("results/jax/vn_bet_B*.json"), key=lambda f: float(f.split("_B")[1][:-5]))
    if not files:
        return
    Bs = np.linspace(0.25, 5, 100)
    th = np.array([closed_form(B) for B in Bs])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, (nm, col) in enumerate(zip(["a (stop bluffing)", "b (start value-betting)", "c (P2 starts calling)"],
                                      ["tab:red", "tab:green", "tab:blue"])):
        ax[0].plot(Bs, th[:, k], color=col, label=f"closed form {nm}")
    print("\nbet-size sweep: B | learned (a, b, c) mean over seeds, PPO+magnet | closed form | exploitability")
    for f in files:
        r = json.load(open(f))
        B = float(f.split("_B")[1][:-5])
        for i, run in enumerate(r["runs"]):
            if run["config"].get("magnet_coef", 0) == 0:
                continue
            probs = np.array(r["final_probs"][i])
            a_, b_, c_ = thresholds(probs[:N, 1], probs[N:, 1])
            for k, (v, col) in enumerate(zip([a_, b_, c_], ["tab:red", "tab:green", "tab:blue"])):
                ax[0].scatter(B, v, color=col, s=18, zorder=3)
        idx = [i for i, run in enumerate(r["runs"]) if run["config"].get("magnet_coef", 0) > 0]
        ths = np.array([thresholds(np.array(r["final_probs"][i])[:N, 1], np.array(r["final_probs"][i])[N:, 1])
                        for i in idx])
        e = np.mean([np.mean(r["expl"][i][-5:]) for i in idx])
        ax[1].scatter(B, e, color="k")
        print(f"  {B:4g} | {np.round(np.nanmean(ths, 0), 3)} | {np.round(closed_form(B), 3)} | {e:.4f}")
    ax[0].set(xlabel="bet size B (pot = 2)", ylabel="hand threshold", title="Learned thresholds (dots) vs. theory")
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="bet size B", ylabel="exploitability (last 5 evals)", yscale="log",
              title="PPO + magnet, final exploitability")
    plt.tight_layout()
    plt.savefig("../figures/figs_vn_bets.png", dpi=150)
    print("saved figs_vn_bets.png")


if __name__ == "__main__":
    plot_methods()
    plot_bets()
