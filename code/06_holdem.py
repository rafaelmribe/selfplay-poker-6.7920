"""Step 4: self-play PPO variants on heads-up limit Hold'em, then a duplicate round-robin tournament.

Train one variant (checkpoint saved to checkpoints/holdem__<variant>__s<seed>.pt):
  .venv/bin/python 06_holdem.py train --variant ppo_magnet --episodes 2000000 --seed 0
Tournament between all saved checkpoints plus fixed bots:
  .venv/bin/python 06_holdem.py tournament --deals 20000
"""
import argparse
import glob
import json
import os
import zlib

import numpy as np
import torch

import holdem as H
import poker_rl as R

VARIANTS = {
    "ppo": dict(),
    "ppo_pool": dict(pool_prob=0.5),
    "ppo_magnet": dict(magnet_coef=0.2),
    "ppo_pool_magnet": dict(pool_prob=0.5, magnet_coef=0.2),
    # Fix experiment (Dec 1): magnet strength scaled up (Leduc showed 0.2 is too weak), and fixed rule bots
    # (always-raise, always-call) mixed into the opponents for 20% of training games.
    "ppo_magnet1": dict(magnet_coef=1.0),
    "ppo_pool_magnet1": dict(pool_prob=0.5, magnet_coef=1.0),
    "ppo_bots": dict(fixed_bots=["raise", "call"], fixed_prob=0.2),
    "ppo_bots_magnet1": dict(fixed_bots=["raise", "call"], fixed_prob=0.2, magnet_coef=1.0),
}
BOT_PREF = {"raise": (H.RAISE, H.CALL), "call": (H.CALL,)}


def train(variant, episodes, seed, base, evals, device_threads):
    torch.set_num_threads(device_threads)
    game = H.load_hulhe()
    cfg = dict(base, **VARIANTS[variant])
    epi = cfg.get("episodes_per_iter", 1024)
    cfg["episodes_per_iter"] = epi
    iters = max(1, episodes // epi)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results/holdem", exist_ok=True)
    ck = f"checkpoints/holdem__{variant}__s{seed}.pt"
    os.makedirs("checkpoints/resume", exist_ok=True)
    res_path = f"results/holdem/{variant}__s{seed}.json"

    def write_meta(out, finished):
        meta = {k: v for k, v in out.items() if k != "net"}
        meta.update(variant=variant, seed=seed, config=cfg, hidden=cfg.get("hidden", 128),
                    episodes_target=episodes, finished=finished)
        with open(res_path + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(res_path + ".tmp", res_path)

    # Rerunning the same command after a timeout/preemption continues from checkpoints/resume/.
    kw = {k: v for k, v in cfg.items() if k != "fixed_bots"}
    kw["fixed_opps"] = [R.FixedPolicyNet(BOT_PREF[b], b) for b in cfg.get("fixed_bots", [])]
    out = R.run_ppo_selfplay(game, iters, eval_every=max(1, iters // evals), seed=seed,
                             evaluator=H.baseline_evaluator(game), checkpoint=ck,
                             resume=f"checkpoints/resume/holdem__{variant}__s{seed}.pt",
                             on_eval=lambda o: write_meta(o, False), **kw)
    torch.save(out["net"].state_dict(), ck)
    write_meta(out, True)
    last = {k: round(v[-1]) for k, v in out.items() if k.startswith("vs_")}
    print(f"{variant} s{seed}: {last} after {out['time'][-1]:.0f}s", flush=True)


def load_agent(path):
    game = H.load_hulhe()
    meta_path = path.replace("checkpoints/holdem__", "results/holdem/").replace(".pt", ".json")
    hidden = json.load(open(meta_path)).get("hidden", 128) if os.path.exists(meta_path) else 128
    net = R.PolicyValueNet(game.information_state_tensor_size(), game.num_distinct_actions(), hidden)
    net.load_state_dict(torch.load(path))
    net.eval()
    name = os.path.basename(path)[len("holdem__"):-3]
    return H.NetAgent(net, name=name)


def finished_checkpoints():
    """Final checkpoints whose training run completed (runs cut off by a timeout are skipped)."""
    keep = []
    for p in sorted(glob.glob("checkpoints/holdem__*.pt")):
        meta = p.replace("checkpoints/holdem__", "results/holdem/").replace(".pt", ".json")
        if os.path.exists(meta) and not json.load(open(meta)).get("finished", True):
            print(f"skipping unfinished run {os.path.basename(p)}", flush=True)
            continue
        keep.append(p)
    return keep


def tournament(deals):
    game = H.load_hulhe()
    agents = [load_agent(p) for p in finished_checkpoints()]
    agents += [H.FixedAgent("call"), H.FixedAgent("raise"), H.RandomAgent(0)]
    n = len(agents)
    names = [a.name for a in agents]
    os.makedirs("results/holdem", exist_ok=True)
    # Each match is cached by the two agents' names as soon as it finishes, so a rerun (after a timeout,
    # or after more runs finish) only plays the missing matches. Seeds depend on the names, not positions.
    part_path = f"results/holdem/tournament_partial_{deals}.json"
    done = json.load(open(part_path))["pairs"] if os.path.exists(part_path) else {}
    todo = sum(f"{a}|{b}" not in done for i, a in enumerate(names) for b in names[i + 1:])
    print(f"{n} agents, {n * (n - 1) // 2} matches, {todo} still to play", flush=True)
    table = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            key = f"{names[i]}|{names[j]}"
            if key not in done:
                seed = zlib.crc32(key.encode()) % (2**31)
                done[key] = H.duplicate_match(game, agents[i], agents[j], deals, seed=seed)[0]
                json.dump({"pairs": done}, open(part_path + ".tmp", "w"))
                os.replace(part_path + ".tmp", part_path)
                print(f"  {names[i]} vs {names[j]}: {done[key]:.0f} mbb/h", flush=True)
            table[i, j], table[j, i] = done[key], -done[key]
    order = np.argsort(-table.mean(1))
    print("Duplicate round robin, mbb/hand (row vs column); sorted by average")
    print(" " * 24 + "".join(f"{names[k][:10]:>11s}" for k in order) + "     mean")
    for k in order:
        print(f"{names[k][:23]:24s}" + "".join(f"{table[k, c]:11.0f}" for c in order)
              + f"{table[k].mean():9.0f}")
    json.dump({"names": names, "table": table.tolist(), "deals": deals},
              open("results/holdem/tournament.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "tournament"])
    ap.add_argument("--variant", default="ppo")
    ap.add_argument("--episodes", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default='{"hidden": 256, "lr": 3e-4, "episodes_per_iter": 1024}')
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--deals", type=int, default=20000)
    a = ap.parse_args()
    if a.mode == "train":
        train(a.variant, a.episodes, a.seed, json.loads(a.base), a.evals, a.threads)
    else:
        tournament(a.deals)
