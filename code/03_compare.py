"""Step 3: compare solvers / self-play methods on Kuhn and Leduc by exact exploitability.

Usage:
  .venv/bin/python 03_compare.py --game kuhn_poker --method all
  .venv/bin/python 03_compare.py --game leduc_poker --method ppo_pool --seeds 0 1 2
Results go to results/<game>__<method>__s<seed>.json; plot with 04_plot.py.
"""
import argparse
import json
import os

import pyspiel

import poker_rl as R

CONFIGS = {
    "kuhn_poker": dict(cfr_iters=2000, mmd_iters=2000, nfsp_episodes=300_000, nfsp_eval=10_000,
                       dcfr_budgets=[10, 30, 100], dcfr_trav=100, ppo_iters=800, ppo_eval=20),
    "leduc_poker": dict(cfr_iters=1000, mmd_iters=1000, nfsp_episodes=1_000_000, nfsp_eval=25_000,
                        dcfr_budgets=[10, 30, 60], dcfr_trav=300, ppo_iters=1500, ppo_eval=25),
}

PPO_VARIANTS = {
    "ppo": dict(),
    "ppo_pool": dict(pool_prob=0.5),
    "ppo_magnet": dict(magnet_coef=0.2),
    "ppo_pool_magnet": dict(pool_prob=0.5, magnet_coef=0.2),
}


def run(game_name, method, seed):
    c = CONFIGS[game_name]
    game = pyspiel.load_game(game_name)
    if method == "cfr_plus":
        return R.run_cfr_plus(game, c["cfr_iters"], eval_every=max(1, c["cfr_iters"] // 100))
    if method == "mmd":
        return R.run_mmd(game, c["mmd_iters"], eval_every=max(1, c["mmd_iters"] // 100))
    if method == "nfsp":
        return R.run_nfsp(game_name, c["nfsp_episodes"], c["nfsp_eval"], seed=seed)
    if method == "deep_cfr":
        return R.run_deep_cfr(game, c["dcfr_budgets"], traversals=c["dcfr_trav"], seed=seed)
    if method in PPO_VARIANTS:
        return R.run_ppo_selfplay(game, c["ppo_iters"], c["ppo_eval"], seed=seed,
                                  **PPO_VARIANTS[method])
    raise ValueError(method)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn_poker")
    ap.add_argument("--method", default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    methods = (["cfr_plus", "mmd", "nfsp", "deep_cfr"] + list(PPO_VARIANTS)
               if args.method == "all" else [args.method])
    os.makedirs("results", exist_ok=True)
    for m in methods:
        seeds = [0] if m in ("cfr_plus", "mmd") else args.seeds
        for s in seeds:
            out = run(args.game, m, s)
            out.update(game=args.game, method=m, seed=s)
            with open(f"results/{args.game}__{m}__s{s}.json", "w") as f:
                json.dump({k: v for k, v in out.items() if k != "net"}, f)
            extra = f" (avg iterate {out['expl_avg'][-1]:.4f})" if "expl_avg" in out else ""
            print(f"{args.game} {m} seed {s}: final exploitability {out['expl'][-1]:.4f}{extra} "
                  f"in {out['time'][-1]:.0f}s", flush=True)
