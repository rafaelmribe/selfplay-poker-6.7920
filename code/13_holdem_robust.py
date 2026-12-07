"""Hold'em fix experiment: does a fix remove the always-raise leak, and does it generalize?
Every finished checkpoint plays (duplicate format) the bots seen in training by some variants
(always-call, always-raise), the random bot, and four HELD-OUT rule bots that no variant trained against.
  .venv/bin/python 13_holdem_robust.py [--deals 10000]
-> results/holdem/robust.json (cached per match, resumable), figs_holdem_robust.png, summary table.
"""
import argparse
import glob
import json
import os
import re
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import holdem as H
from importlib import import_module

T = import_module("06_holdem")  # load_agent, finished_checkpoints

VARIANTS = ["ppo", "ppo_pool", "ppo_magnet", "ppo_pool_magnet",
            "ppo_magnet1", "ppo_pool_magnet1", "ppo_bots", "ppo_bots_magnet1"]
LABEL = {"ppo": "PPO", "ppo_pool": "PPO + pool", "ppo_magnet": "PPO + anchor 0.2",
         "ppo_pool_magnet": "PPO + pool + anchor 0.2", "ppo_magnet1": "PPO + anchor 1.0",
         "ppo_pool_magnet1": "PPO + pool + anchor 1.0", "ppo_bots": "PPO + bots in pool",
         "ppo_bots_magnet1": "PPO + bots + anchor 1.0"}
SEEN = ["call", "raise"]
HELD_OUT = list(H.RuleAgent.STYLES)
OPPONENTS = SEEN + ["random"] + HELD_OUT


def make_bot(name):
    if name in ("call", "raise"):
        return H.FixedAgent(name)
    if name == "random":
        return H.RandomAgent(0)
    return H.RuleAgent(name, seed=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=10000)
    a = ap.parse_args()
    game = H.load_hulhe()
    path = f"results/holdem/robust_{a.deals}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for ck in T.finished_checkpoints():
        agent = T.load_agent(ck)
        for opp in OPPONENTS:
            key = f"{agent.name}|{opp}"
            if key in res:
                continue
            res[key] = H.duplicate_match(game, agent, make_bot(opp), a.deals,
                                         seed=zlib.crc32(opp.encode()) % 2**31)[0]  # same deals for every agent
            json.dump(res, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
        print(f"{agent.name:24s} " + " ".join(f"{o[:8]:>8s} {res[agent.name + '|' + o]:6.0f}" for o in OPPONENTS),
              flush=True)

    # per-variant mean and seed spread
    rows = []
    for v in VARIANTS:
        names = sorted({k.split("|")[0] for k in res if re.fullmatch(rf"{v}__s\d", k.split("|")[0])})
        if not names:
            continue
        M = np.array([[res[f"{n}|{o}"] for o in OPPONENTS] for n in names])
        rows.append((v, M.mean(0), M.std(0), len(names)))
    print(f"\nmbb/hand vs each bot (mean over seeds); held-out = {HELD_OUT}")
    print(f"{'variant':26s}" + "".join(f"{o[:10]:>11s}" for o in OPPONENTS) + "   held-out mean")
    for v, m, s, n in rows:
        ho = m[[OPPONENTS.index(o) for o in HELD_OUT]].mean()
        print(f"{LABEL[v]:26s}" + "".join(f"{x:11.0f}" for x in m) + f"{ho:15.0f}   (n={n})")

    # figure: heat table, variants x opponents
    if rows:
        M = np.array([r[1] for r in rows]) / 1000  # mbb/hand -> big blinds per hand
        fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.8))
        lim = np.abs(M).max()
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j]) > 0.6 * lim else "#222222")
        ax.set_xticks(range(len(OPPONENTS)), [("held-out: " if o in HELD_OUT else "") + o for o in OPPONENTS],
                      rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), [LABEL[r[0]] for r in rows], fontsize=8)
        ax.axvline(len(SEEN) + 0.5, color="#444444", lw=1)
        ax.set_title(f"Hold'em: big blinds won per hand vs fixed bots (mean of seeds, {a.deals:,} duplicate deals)",
                     fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="big blinds per hand (positive = agent wins)")
        plt.tight_layout()
        plt.savefig("../figures/figs_holdem_robust.png", dpi=150)
        print("saved figs_holdem_robust.png")


if __name__ == "__main__":
    main()
