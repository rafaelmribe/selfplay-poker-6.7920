"""Plot exploitability curves from results/*.json (mean over seeds, shaded min-max)."""
import glob
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"cfr_plus": "k", "mmd": "tab:purple", "nfsp": "tab:brown", "deep_cfr": "tab:gray",
          "ppo": "tab:blue", "ppo_pool": "tab:orange", "ppo_magnet": "tab:green",
          "ppo_pool_magnet": "tab:red"}


def load(game):
    runs = defaultdict(list)
    for f in glob.glob(f"results/{game}__*.json"):
        r = json.load(open(f))
        runs[r["method"]].append(r)
    return runs


def summary(game):
    rows = []
    for m, rs in sorted(load(game).items()):
        fin = [r["expl"][-1] for r in rs]
        avg = [r["expl_avg"][-1] for r in rs if "expl_avg" in r]
        rows.append((m, len(rs), np.mean(fin), np.std(fin), np.mean(avg) if avg else np.nan,
                     np.mean([r["time"][-1] for r in rs])))
    print(f"\n{game}: method, seeds, final expl (mean +- sd), avg-iterate expl, seconds")
    for m, n, mu, sd, av, t in rows:
        print(f"  {m:16s} {n}  {mu:.4f} +- {sd:.4f}   {av:.4f}   {t:6.0f}")


if __name__ == "__main__":
    games = ["kuhn_poker", "leduc_poker"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, game in enumerate(games):
        runs = load(game)
        if not runs:
            continue
        summary(game)
        for m, rs in runs.items():
            c = COLORS.get(m, None)
            # left: sample-based methods vs episodes; right: everything vs wall-clock
            if rs[0]["x_label"] == "episodes":
                n = min(len(r["x"]) for r in rs)
                x = np.array(rs[0]["x"][:n])
                y = np.array([r["expl"][:n] for r in rs])
                axes[row, 0].plot(x, y.mean(0), color=c, label=m)
                axes[row, 0].fill_between(x, y.min(0), y.max(0), color=c, alpha=0.15)
                if "expl_avg" in rs[0]:
                    ya = np.array([r["expl_avg"][:n] for r in rs])
                    axes[row, 0].plot(x, ya.mean(0), "--", color=c, lw=1)
            for r in rs:
                axes[row, 1].plot(r["time"], r["expl"], color=c, alpha=0.6,
                                  label=m if r is rs[0] else None,
                                  marker="o" if m == "deep_cfr" else None)
        for ax, xl in zip(axes[row], ["episodes (solid: last iterate, dashed: average)",
                                      "wall-clock seconds (laptop CPU)"]):
            ax.set_yscale("log")
            ax.set_xlabel(xl)
            ax.set_ylabel("exploitability")
            ax.set_title(game)
            ax.legend(fontsize=7)
        axes[row, 1].set_xscale("log")
    plt.tight_layout()
    plt.savefig("../figures/figs_compare.png", dpi=150)
    print("saved figs_compare.png")
