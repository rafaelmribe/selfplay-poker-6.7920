"""Solver checks.

1. The public tree's infoset / infoset-action counts equal the exact counter's (face-down off).
2. Independent cross-check with OpenSpiel on the raw (unabstracted) game for reduced decks:
   - OpenSpiel's exploitability of our average strategy == our exploitability;
   - OpenSpiel's value of our strategy == our value;
   - OpenSpiel's own CFR+ game value agrees with ours within the two exploitability bounds
     (this also checks that the strength-class abstraction is lossless).

Run:  python truco/test_solver.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from count_infosets import InfosetCounter  # noqa: E402
from engine import ACCEPT, FOLD, RAISE, parse  # noqa: E402
from solver import CFRPlus, TrucoTree, abstract_deck  # noqa: E402

from open_spiel.python import policy as os_policy  # noqa: E402
from open_spiel.python.algorithms import cfr, exploitability, expected_game_score  # noqa: E402

import openspiel_truco  # noqa: E402

NAMES = {RAISE: "R", ACCEPT: "A", FOLD: "F"}


class AbstractPolicy(os_policy.Policy):
    """Our class-level strategy, played in the raw game (ties between same-class slots split evenly)."""

    def __init__(self, game, tree, strat, cls):
        super().__init__(game, [0, 1])
        self.tree, self.strat, self.cls = tree, strat, cls

    def action_probabilities(self, state, player_id=None):
        e, t, cls = state.engine, self.tree, self.cls
        p = e.current_player()
        hist = tuple((q, NAMES[a]) if a in NAMES else (q, "P", cls[c]) for q, a, c in e.history)
        n = t.index[hist]
        h = [0] * t.K
        for c in e.hands[p]:
            h[cls[c]] += 1
        hidx = t.hand_index[tuple(h)]
        row = int(np.searchsorted(t.cons[n], hidx))
        assert t.cons[n][row] == hidx
        prob = dict(zip(t.labels[n], self.strat(n)[row]))
        legal = e.legal_actions()
        out = {}
        for a in legal:
            if a in NAMES:
                out[a] = prob[NAMES[a]]
            else:
                k = cls[e.hands[p][a]]
                same = [b for b in legal if b < 3 and cls[e.hands[p][b]] == k]
                out[a] = prob[("P", k)] / len(same)
        return out


def test_counts_match_counter():
    for copies in ([3, 1, 2, 1], [2, 1, 2, 1, 1, 1], [1, 2, 1, 2, 1, 1], [4, 4, 2, 1, 1]):
        tree = TrucoTree(copies)
        ref = InfosetCounter(copies, False).count()
        assert (tree.num_infosets, tree.num_infoset_actions) == (ref["infosets"], ref["infoset_actions"]), copies
        print(f"  copies {copies}: {tree.num_infosets:,} infosets match the counter")


def crosscheck(deck, vira, iters=300, os_iters=100):
    vira_c = parse(vira) if vira else None
    cls, copies = abstract_deck(vira_c, [parse(c) for c in deck.split()])
    game = openspiel_truco.load(deck, vira)
    tree = TrucoTree(copies, keep_index=True)
    solver = CFRPlus(tree)
    solver.iterate(iters)
    val, _, ex = solver.evaluate()

    t0 = time.time()
    pol = AbstractPolicy(game, tree, solver.average, cls)
    os_ex = exploitability.exploitability(game, pol)
    os_val = expected_game_score.policy_value(game.new_initial_state(), [pol, pol])[0]
    print(f"  [{deck} | vira {vira or 'mineiro'}] ours: value {val:+.6f} expl {ex:.3e} | "
          f"OpenSpiel on our policy: value {os_val:+.6f} expl {os_ex:.3e} [{time.time() - t0:.0f}s]")
    assert abs(os_ex - ex) < 1e-9 and abs(os_val - val) < 1e-9

    t0 = time.time()
    ref = cfr.CFRPlusSolver(game)
    for _ in range(os_iters):
        ref.evaluate_and_update_policy()
    avg = ref.average_policy()
    ref_val = expected_game_score.policy_value(game.new_initial_state(), [avg, avg])[0]
    ref_ex = exploitability.exploitability(game, avg)
    print(f"    OpenSpiel CFR+ on the raw game ({os_iters} iters): value {ref_val:+.6f} expl {ref_ex:.3e} "
          f"[{time.time() - t0:.0f}s]; |value gap| {abs(ref_val - val):.2e} <= bound {ex + ref_ex:.2e}")
    assert abs(ref_val - val) <= ex + ref_ex + 1e-9


def test_openspiel_crosscheck():
    crosscheck("5s 5h 3d 3s Qh Jd", "7d")  # Paulista, vira 7♦: Q♥ is a manilha
    crosscheck("4c 7d 7s 3h 3s Kd", "")  # Mineiro: 4♣ and 7♦ are manilhas


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
