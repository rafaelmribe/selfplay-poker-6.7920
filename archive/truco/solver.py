"""Vector-form public-tree CFR+ for heads-up Truco (one hand, face-down cards off).

Works on the lossless strength-class abstraction of count_infosets.py: a game is a vector
`copies[k]` (cards of strength class k, weakest first). A hand type is a multiset of 3 classes.

Why public-tree CFR works so well here: with face-down cards off, every action except the deal
is public and the hand's winner is a public function of the history. So the terminal payoff
is one number per public terminal node, and a player's counterfactual values for all of their
hand types at once are  u * (W @ opponent_reach),  where W[h0, h1] = number of raw deals giving
hand types (h0, h1) (chance + card removal, exact). One recursive pass over the public tree
carries a vector over hand types, and the infosets at a public node are its consistent hands.

This is the reference implementation (Python + NumPy, fine for reduced decks up to ~10^5 public
nodes). The full Mineiro game (29M public nodes, 325M infosets) needs the compiled port.

Usage:  python truco/solver.py --deck "5s 5h 5c 3d 3s Qh Jd" --vira 7d --iters 300
        python truco/solver.py --deck "4c 7d 7s 7c 3h 3s 4h Kd" --iters 300      # Mineiro
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from engine import DRAW, STAKES, TIE, TOP, hand_outcome, parse, strength  # noqa: E402

ANY = 2
HAND = 3


def abstract_deck(vira, deck):
    """Real cards -> (card -> class, copies per class). Classes are ordered by strength."""
    strengths = sorted({strength(c, vira) for c in deck})
    cls = {c: strengths.index(strength(c, vira)) for c in deck}
    return cls, [sum(cls[c] == k for c in deck) for k in range(len(strengths))]


class TrucoTree:
    def __init__(self, copies, keep_index=False):
        self.copies = c = tuple(copies)
        self.K = K = len(c)
        hands = []
        for combo in itertools.combinations_with_replacement(range(K), HAND):
            h = [0] * K
            for k in combo:
                h[k] += 1
            if all(h[k] <= c[k] for k in range(K)):
                hands.append(tuple(h))
        self.hands = hands
        self.hand_index = {h: i for i, h in enumerate(hands)}
        self.H = np.array(hands, dtype=np.int64)  # N x K
        N = self.N = len(hands)
        W = np.zeros((N, N))
        for a, h0 in enumerate(hands):
            for b, h1 in enumerate(hands):
                w = 1
                for k in range(K):
                    if h0[k] + h1[k] > c[k]:
                        w = 0
                        break
                    w *= math.comb(c[k], h0[k]) * math.comb(c[k] - h0[k], h1[k])
                W[a, b] = w
        self.W, self.Wt, self.Z = W, W.T.copy(), W.sum()
        # node storage (decision nodes have player >= 0; terminals player = -1)
        self.player, self.children, self.labels, self.cons, self.legal, self.payoff0 = [], [], [], [], [], []
        self.keep_index = keep_index
        self.index = {}
        self._cons_cache = {}
        z = (0,) * K
        self.root = self._build(z, z, (), 0, None, 0, ANY, None, None, False, ())
        self.decision_nodes = [n for n, p in enumerate(self.player) if p >= 0]
        # terminal children of each decision node: their payoffs are public, so all of them share
        # one matrix-vector product with W (the key saving for the full game)
        self.term = {n: [(a, self.payoff0[ch]) for a, ch in enumerate(self.children[n]) if self.player[ch] < 0]
                     for n in self.decision_nodes}
        self.inner = {n: [(a, ch) for a, ch in enumerate(self.children[n]) if self.player[ch] >= 0]
                      for n in self.decision_nodes}
        self.num_infosets = sum(len(self.cons[n]) for n in self.decision_nodes)
        self.num_infoset_actions = int(sum(self.legal[n].sum() for n in self.decision_nodes))

    # --- tree construction ------------------------------------------------------
    def _consistent(self, fu_p, fu_o):
        key = (fu_p, fu_o)
        if key not in self._cons_cache:
            ok = np.all(self.H >= np.array(fu_p), 1) & np.all(self.H + np.array(fu_o) <= np.array(self.copies), 1)
            self._cons_cache[key] = np.nonzero(ok)[0]
        return self._cons_cache[key]

    def _new(self, hist, player, payoff0=0.0):
        n = len(self.player)
        self.player.append(player)
        self.children.append([])
        self.labels.append([])
        self.cons.append(None)
        self.legal.append(None)
        self.payoff0.append(payoff0)
        if self.keep_index:
            self.index[hist] = n
        return n

    def _end(self, outcome, stake, hist):
        v = 0.0 if outcome == DRAW else (STAKES[stake] if outcome == 0 else -STAKES[stake])
        return self._new(hist, -1, v)

    def _after_card(self, p, fu, cls, tricks, leader, first, stake, right, hist):
        if first is None:
            return self._build(fu[0], fu[1], tricks, leader, cls, stake, right, None, None, False, hist)
        w = leader if first > cls else (1 - leader) if cls > first else TIE
        tricks = tricks + (w,)
        out = hand_outcome(list(tricks))
        if out is not None:
            return self._end(out, stake, hist)
        nl = leader if w == TIE else w
        return self._build(fu[0], fu[1], tricks, nl, None, stake, right, None, None, False, hist)

    def _build(self, fu0, fu1, tricks, leader, first, stake, right, proposed, resp, raised, hist):
        fu = (fu0, fu1)
        p = resp if proposed is not None else (leader if first is None else 1 - leader)
        n = self._new(hist, p)
        cons = self._consistent(fu[p], fu[1 - p])
        kids, labels, cols = [], [], []
        if proposed is not None:  # answering a raise
            labels.append("A")
            kids.append(self._build(fu0, fu1, tricks, leader, first, proposed, p, None, None, True, hist + ((p, "A"),)))
            labels.append("F")  # the raiser (1 - p) wins the last accepted value
            kids.append(self._end(1 - p, stake, hist + ((p, "F"),)))
            if proposed < TOP:
                labels.append("R")
                kids.append(self._build(fu0, fu1, tricks, leader, first, proposed, right, proposed + 1, 1 - p,
                                        False, hist + ((p, "R"),)))
            cols = [np.ones(len(cons), bool)] * len(labels)
        else:
            if (not raised) and stake < TOP and right in (ANY, p):
                labels.append("R")
                kids.append(self._build(fu0, fu1, tricks, leader, first, stake, right, stake + 1, 1 - p, False,
                                        hist + ((p, "R"),)))
                cols.append(np.ones(len(cons), bool))
            rem = self.H[cons] - np.array(fu[p])
            for k in range(self.K):
                if fu[p][k] + fu[1 - p][k] >= self.copies[k]:
                    continue
                nfu = list(fu)
                nfu[p] = fu[p][:k] + (fu[p][k] + 1,) + fu[p][k + 1:]
                labels.append(("P", k))
                kids.append(self._after_card(p, nfu, k, tricks, leader, first, stake, right, hist + ((p, "P", k),)))
                cols.append(rem[:, k] >= 1)
        self.children[n], self.labels[n] = kids, labels
        self.cons[n], self.legal[n] = cons, np.stack(cols, 1)
        return n


class CFRPlus:
    """Alternating-update CFR+ (regret matching+, linear averaging) on a TrucoTree."""

    def __init__(self, tree: TrucoTree):
        self.t = tree
        self.R = {n: np.zeros(tree.legal[n].shape) for n in tree.decision_nodes}
        self.S = {n: np.zeros(tree.legal[n].shape) for n in tree.decision_nodes}
        self.iteration = 0

    @staticmethod
    def _normalize(x, legal):
        x = np.where(legal, x, 0.0)
        tot = x.sum(1, keepdims=True)
        uni = legal / legal.sum(1, keepdims=True)
        return np.where(tot > 0, x / np.where(tot > 0, tot, 1), uni)

    def current(self, n):
        return self._normalize(self.R[n], self.t.legal[n])

    def average(self, n):
        return self._normalize(self.S[n], self.t.legal[n])

    def _cfr(self, n, i, reach_o, w):
        """Counterfactual values of traverser i for all hand types at decision node n."""
        t = self.t
        p, cons, legal = t.player[n], t.cons[n], t.legal[n]
        Wi = t.W if i == 0 else t.Wt
        sign = 1.0 if i == 0 else -1.0
        sigma = self.current(n)
        v = np.zeros(t.N)
        if p == i:
            vals = np.zeros(legal.shape)
            if t.term[n]:
                q = (Wi @ reach_o)[cons]
                for a, u0 in t.term[n]:
                    vals[:, a] = sign * u0 * q
            for a, ch in t.inner[n]:
                vals[:, a] = self._cfr(ch, i, reach_o, w)[cons]
            v_cons = (sigma * vals).sum(1)
            self.R[n] = np.maximum(self.R[n] + np.where(legal, vals - v_cons[:, None], 0.0), 0.0)
            v[cons] = v_cons
            return v
        self.S[n] += w * reach_o[cons, None] * sigma
        if t.term[n]:
            agg = sum(sign * u0 * sigma[:, a] for a, u0 in t.term[n])
            if np.any(agg):
                r = np.zeros(t.N)
                r[cons] = reach_o[cons] * agg
                v += Wi @ r
        for a, ch in t.inner[n]:
            r = np.zeros(t.N)
            r[cons] = reach_o[cons] * sigma[:, a]
            if r.any():
                v += self._cfr(ch, i, r, w)
        return v

    def iterate(self, k=1):
        for _ in range(k):
            self.iteration += 1
            for i in (0, 1):
                self._cfr(self.t.root, i, np.ones(self.t.N), float(self.iteration))

    # --- evaluation --------------------------------------------------------------
    def _br(self, n, i, reach_o, strat):
        t = self.t
        p, cons, legal = t.player[n], t.cons[n], t.legal[n]
        Wi = t.W if i == 0 else t.Wt
        sign = 1.0 if i == 0 else -1.0
        v = np.zeros(t.N)
        if p == i:
            vals = np.zeros(legal.shape)
            if t.term[n]:
                q = (Wi @ reach_o)[cons]
                for a, u0 in t.term[n]:
                    vals[:, a] = sign * u0 * q
            for a, ch in t.inner[n]:
                vals[:, a] = self._br(ch, i, reach_o, strat)[cons]
            v[cons] = np.where(legal, vals, -np.inf).max(1)
            return v
        sigma = strat(n)
        if t.term[n]:
            agg = sum(sign * u0 * sigma[:, a] for a, u0 in t.term[n])
            if np.any(agg):
                r = np.zeros(t.N)
                r[cons] = reach_o[cons] * agg
                v += Wi @ r
        for a, ch in t.inner[n]:
            r = np.zeros(t.N)
            r[cons] = reach_o[cons] * sigma[:, a]
            if r.any():
                v += self._br(ch, i, r, strat)
        return v

    def _value(self, n, r0, r1, strat):
        t = self.t
        p = t.player[n]
        if p < 0:
            return 0.0 if t.payoff0[n] == 0.0 else t.payoff0[n] * (r0 @ t.W @ r1)
        cons, sigma, tot = t.cons[n], strat(n), 0.0
        for a, ch in enumerate(t.children[n]):
            r = np.zeros(t.N)
            r[cons] = (r0 if p == 0 else r1)[cons] * sigma[:, a]
            if r.any():
                tot += self._value(ch, r, r1, strat) if p == 0 else self._value(ch, r0, r, strat)
        return tot

    def evaluate(self, strat=None):
        """Returns (value of the profile for player 0, best-response values, exploitability).
        Exploitability = (BR_0 + BR_1) / 2 = NashConv / 2, in points per hand."""
        strat = strat or self.average
        one = np.ones(self.t.N)
        br = [self._br(self.t.root, i, one, strat).sum() / self.t.Z for i in (0, 1)]
        val = self._value(self.t.root, one, one, strat) / self.t.Z
        return val, br, (br[0] + br[1]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True, help="cards, e.g. '5s 5h 5c 3d 3s Qh Jd'")
    ap.add_argument("--vira", default="", help="Paulista vira (e.g. 7d); empty = Mineiro")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=25)
    a = ap.parse_args()
    vira = parse(a.vira) if a.vira else None
    _, copies = abstract_deck(vira, [parse(x) for x in a.deck.split()])
    t0 = time.time()
    tree = TrucoTree(copies)
    print(f"copies {copies}: {tree.N} hand types, {len(tree.decision_nodes):,} public decision nodes, "
          f"{tree.num_infosets:,} infosets, {tree.num_infoset_actions:,} infoset-actions "
          f"[built in {time.time() - t0:.1f}s]", flush=True)
    solver = CFRPlus(tree)
    t0 = time.time()
    while solver.iteration < a.iters:
        solver.iterate(a.eval_every)
        val, br, ex = solver.evaluate()
        print(f"  iter {solver.iteration:5d}  value(p0) {val:+.5f}  BR {br[0]:+.5f} {br[1]:+.5f}  "
              f"exploitability {ex:.2e}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
