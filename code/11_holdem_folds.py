"""Why do the self-play Hold'em agents lose to always-raise? Measure how often they fold to it, and how
often those folds give up a pot they would have won.

Each trained agent plays always-raise in both seats. At every agent decision where folding is legal we
record P(fold) from the policy and the agent's chance of winning at showdown against the maniac's actual
cards (Monte Carlo over the remaining board; ties count 1/2). Against a player who never folds, calling
is right whenever that chance beats the pot odds, so P(fold) should be ~0 above ~25% equity.
  .venv/bin/python 11_holdem_folds.py [--deals 1000] [--rollouts 16]
-> results/holdem/folds.json, figs_holdem_folds.png
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import holdem as H
import poker_rl as R

VARIANTS = ["ppo", "ppo_pool", "ppo_magnet", "ppo_pool_magnet",
            "ppo_magnet1", "ppo_pool_magnet1", "ppo_bots", "ppo_bots_magnet1"]
LABEL = {"ppo": "PPO", "ppo_pool": "PPO + pool", "ppo_magnet": "PPO + magnet 0.2",
         "ppo_pool_magnet": "PPO + pool + magnet 0.2", "ppo_magnet1": "PPO + magnet 1.0",
         "ppo_pool_magnet1": "PPO + pool + magnet 1.0", "ppo_bots": "PPO + bots in pool",
         "ppo_bots_magnet1": "PPO + bots + magnet 1.0"}
COLOR = {"ppo": "#257de0", "ppo_pool": "#f47230", "ppo_magnet": "#00b894", "ppo_pool_magnet": "#f2a600",
         "ppo_magnet1": "#8e44ad", "ppo_pool_magnet1": "#c0392b", "ppo_bots": "#7f8c8d", "ppo_bots_magnet1": "#111111"}
STREETS = ["preflop", "flop", "turn", "river"]
BINS = np.linspace(0, 1, 11)


def load_net(path, game):
    meta = path.replace("checkpoints/holdem__", "results/holdem/").replace(".pt", ".json")
    hidden = json.load(open(meta)).get("hidden", 128) if os.path.exists(meta) else 128
    net = R.PolicyValueNet(game.information_state_tensor_size(), game.num_distinct_actions(), hidden)
    net.load_state_dict(torch.load(path))
    return net.eval()


def showdown_equity(state, player, rng, k):
    """P(player wins at showdown) if both players just check/call from here (opponent's cards known)."""
    wins = 0.0
    for _ in range(k):
        s = state.clone()
        while not s.is_terminal():
            if s.is_chance_node():
                a, p = zip(*s.chance_outcomes())
                s.apply_action(int(rng.choice(a, p=p)))
            else:
                s.apply_action(H.CALL)
        r = s.returns()[player]
        wins += 1.0 if r > 0 else 0.5 if r == 0 else 0.0
    return wins / k


def street(state):
    return int(re.search(r"Round: (\d)", str(state)).group(1))


def probe(game, net, deals, k, seed):
    """Agent vs always-raise, agent in both seats. Returns arrays (street, equity, p_fold, sampled_fold)."""
    rng = np.random.default_rng(seed)
    maniac = H.FixedAgent("raise")
    rows = []
    for seat in (0, 1):
        for d in range(deals):
            s = game.new_initial_state()
            while not s.is_terminal():
                if s.is_chance_node():
                    a, p = zip(*s.chance_outcomes())
                    s.apply_action(int(rng.choice(a, p=p)))
                    continue
                if s.current_player() != seat:
                    s.apply_action(maniac.act([s], [s.current_player()])[0])
                    continue
                obs = torch.tensor([s.information_state_tensor(seat)], dtype=torch.float32)
                mask = torch.tensor([s.legal_actions_mask(seat)[:3]], dtype=torch.bool)
                with torch.no_grad():
                    pr = torch.softmax(net(obs, mask)[0], -1).numpy()[0].astype(np.float64)
                pr /= pr.sum()
                a = int(rng.choice(3, p=pr))
                if H.FOLD in s.legal_actions():
                    rows.append((street(s), showdown_equity(s, seat, rng, k), pr[H.FOLD], a == H.FOLD))
                s.apply_action(a)
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=1000, help="deals per seat per agent")
    ap.add_argument("--rollouts", type=int, default=16)
    a = ap.parse_args()
    game = H.load_hulhe()
    cache = "results/holdem/folds.json"   # per-agent cache: only new finished agents are probed
    out = json.load(open(cache)) if os.path.exists(cache) else {}
    paths = sorted(p for p in glob.glob("checkpoints/holdem__*.pt"))
    for i, p in enumerate(paths):
        name = os.path.basename(p)[len("holdem__"):-3]
        meta = "results/holdem/" + name + ".json"
        if os.path.exists(meta) and not json.load(open(meta)).get("finished", True):
            print(f"skipping unfinished {name}"); continue
        if name in out:
            continue
        rows = probe(game, load_net(p, game), a.deals, a.rollouts, seed=i)
        st, eq, pf, sf = rows.T
        out[name] = dict(street=st.tolist(), equity=eq.tolist(), p_fold=pf.tolist(), folded=sf.tolist())
        good = eq > 0.5
        print(f"{name:22s} decisions {len(eq):5d} | P(fold) overall {pf.mean():.2f} | "
              f"P(fold | equity>50%) {pf[good].mean():.2f} | folds that were ahead {np.mean(eq[sf == 1] > 0.5):.2f}",
              flush=True)
        os.makedirs("results/holdem", exist_ok=True)
        json.dump(out, open(cache + ".tmp", "w")); os.replace(cache + ".tmp", cache)

    # figure: P(fold) vs showdown equity, mean over seeds per variant; one panel per street + all streets
    fig, axes = plt.subplots(1, 5, figsize=(21, 4), sharey=True)
    centers = (BINS[:-1] + BINS[1:]) / 2
    for v in VARIANTS:
        names = [n for n in out if re.fullmatch(rf"{v}__s\d", n)]
        if not names:
            continue
        for ax, sts in zip(axes, [[0], [1], [2], [3], [0, 1, 2, 3]]):
            curves = []
            for n in names:
                st, eq, pf = (np.array(out[n][k]) for k in ("street", "equity", "p_fold"))
                m = np.isin(st, sts)
                idx = np.digitize(eq[m], BINS[1:-1])
                curves.append([pf[m][idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)])
            ax.plot(centers, np.nanmean(curves, 0), color=COLOR[v], lw=2, marker="o", ms=5, label=LABEL[v])
    for ax, t in zip(axes, STREETS + ["all streets"]):
        ax.axvspan(0.25, 1, color="#eeeeee", zorder=0)
        ax.set(title=f"facing always-raise: {t}", xlabel="chance of winning at showdown", xlim=(0, 1), ylim=(0, 1))
        ax.grid(color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("P(fold)")
    axes[0].text(0.27, 0.95, "folding loses money\nhere (pot odds)", fontsize=8, color="#666666", va="top")
    axes[-1].legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig("../figures/figs_holdem_folds.png", dpi=150)
    print("saved figs_holdem_folds.png")


if __name__ == "__main__":
    main()
