"""Step 1: CFR+ on Kuhn and Leduc poker (OpenSpiel), as the reference solver.

Checks: exploitability -> 0, and Kuhn game value -> -1/18 for player 0.
Run: .venv/bin/python 01_cfr_baseline.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyspiel
from open_spiel.python.algorithms import cfr, exploitability, expected_game_score


def run(game_name, iters, log_every):
    game = pyspiel.load_game(game_name)
    solver = cfr.CFRPlusSolver(game)
    xs, ys = [], []
    t0 = time.time()
    for i in range(1, iters + 1):
        solver.evaluate_and_update_policy()
        if i % log_every == 0 or i == 1:
            expl = exploitability.exploitability(game, solver.average_policy())
            xs.append(i)
            ys.append(expl)
    pol = solver.average_policy()
    value = expected_game_score.policy_value(game.new_initial_state(), [pol, pol])[0]
    print(f"{game_name}: {iters} iters in {time.time() - t0:.1f}s | "
          f"exploitability={ys[-1]:.2e} | value(P0)={value:+.5f}")
    return xs, ys, pol


if __name__ == "__main__":
    plt.figure(figsize=(5, 3.5))
    for name, iters, every in [("kuhn_poker", 2000, 20), ("leduc_poker", 500, 10)]:
        xs, ys, pol = run(name, iters, every)
        plt.loglog(xs, ys, label=name)
        if name == "kuhn_poker":
            print(f"  target Kuhn value = {-1/18:+.5f}")
            # Player 0's betting probability at the first decision with each card (J=0, Q=1, K=2).
            for card, label in enumerate("JQK"):
                state = pyspiel.load_game(name).new_initial_state()
                state.apply_action(card)
                state.apply_action((card + 1) % 3)
                print(f"  P0 holding {label}: P(bet) = {pol.action_probabilities(state)[1]:.3f}")
    plt.xlabel("CFR+ iterations")
    plt.ylabel("exploitability")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../figures/figs_cfr_baseline.png", dpi=150)
    print("saved figs_cfr_baseline.png")
