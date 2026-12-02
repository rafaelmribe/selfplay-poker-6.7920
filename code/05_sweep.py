"""Hyperparameter sweeps for self-play PPO, run in parallel processes (laptop or one cluster node).

Usage:
  .venv/bin/python 05_sweep.py --name leduc_ppo_A --game leduc_poker --episodes 2000000 \
      --grid '{"lr":[1e-4,3e-4,1e-3],"ent_coef":[0,0.02],"episodes_per_iter":[256,1024],"adv_norm":[false,true]}' \
      --seeds 0 --workers 12
Each run saves results/sweeps/<name>/<config-tag>__s<seed>.json; summarize with --summarize.
"""
import argparse
import itertools
import json
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")


def tag_of(cfg):
    return "__".join(f"{k}={v}" for k, v in sorted(cfg.items()))


def work(job):
    import pyspiel
    import torch
    torch.set_num_threads(1)
    import poker_rl as R
    name, game_name, episodes, n_evals, cfg, seed = job
    path = f"results/sweeps/{name}/{tag_of(cfg)}__s{seed}.json"
    if os.path.exists(path):
        return path
    game = pyspiel.load_game(game_name)
    epi = cfg.get("episodes_per_iter", 256)
    iters = max(1, episodes // epi)
    out = R.run_ppo_selfplay(game, iters, eval_every=max(1, iters // n_evals), seed=seed, **cfg)
    out.update(game=game_name, config=cfg, seed=seed)
    with open(path, "w") as f:
        json.dump({k: v for k, v in out.items() if k != "net"}, f)
    if not out["expl"]:
        print(f"{tag_of(cfg)} s{seed}: diverged", flush=True)
        return path
    print(f"{tag_of(cfg)} s{seed}: last {out['expl'][-1]:.3f} | best-of-last-5 avg "
          f"{sum(out['expl'][-5:]) / 5:.3f} | avg-iterate {out['expl_avg'][-1]:.3f} "
          f"| {out['time'][-1]:.0f}s", flush=True)
    return path


def summarize(name):
    import glob
    from collections import defaultdict
    import numpy as np
    by = defaultdict(list)
    for f in glob.glob(f"results/sweeps/{name}/*.json"):
        r = json.load(open(f))
        if r["expl"]:
            by[tag_of(r["config"])].append(r)
    rows = []
    for tag, rs in by.items():
        last5 = [np.mean(r["expl"][-5:]) for r in rs]   # smooths last-iterate oscillation
        avg = [r["expl_avg"][-1] for r in rs]
        rows.append((np.mean(last5), np.std(last5), np.mean(avg), len(rs), tag))
    rows.sort()
    print(f"{name}: mean last-5 exploitability (sd) | avg-iterate | seeds | config")
    for m, s, a, n, tag in rows:
        print(f"  {m:.3f} ({s:.3f}) | {a:.3f} | {n} | {tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--game", default="leduc_poker")
    ap.add_argument("--episodes", type=int, default=2_000_000)
    ap.add_argument("--evals", type=int, default=50)
    ap.add_argument("--grid", default="{}")
    ap.add_argument("--base", default="{}", help="fixed kwargs added to every config")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.name)
        raise SystemExit
    grid, base = json.loads(a.grid), json.loads(a.base)
    keys = list(grid)
    cfgs = [dict(base, **dict(zip(keys, vals))) for vals in itertools.product(*grid.values())]
    os.makedirs(f"results/sweeps/{a.name}", exist_ok=True)
    jobs = [(a.name, a.game, a.episodes, a.evals, c, s) for c in cfgs for s in a.seeds]
    print(f"{len(jobs)} runs on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(work, jobs))
    summarize(a.name)
