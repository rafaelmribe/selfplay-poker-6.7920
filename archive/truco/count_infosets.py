"""Exact information-set count for heads-up Truco Paulista (one hand), rules as in engine.py.

Lossless abstraction: once the vira is known, only a card's strength matters (suits matter only
for the four manilhas, which have distinct strengths). So a game is described by a vector
`copies[k]` = number of cards of strength class k (classes ordered weakest -> strongest).
Full deck, vira of rank v: 9 non-manilha classes with 4 copies, except the vira's own rank
(3 copies), plus 4 manilha classes with 1 copy each.

An infoset of player p = (p, own dealt hand as a multiset of classes, the classes of p's own
face-down cards in order, public history). We walk the public tree once, and at each decision
node count the private histories of the acting player consistent with it. The count below a
public node depends only on its "state" (cards played so far as multisets, trick results,
betting state), so subtrees are memoised on that state; distinct histories are still counted
separately.

Usage:  python truco/count_infosets.py            (both face-down settings)
"""
from __future__ import annotations

import itertools
import sys
import time
from functools import lru_cache

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from engine import FACEDOWN_STRENGTH, TIE, TOP, hand_outcome  # noqa: E402

HAND = 3
# result vector fields
FIELDS = ["infosets_play", "infosets_respond", "ia_play", "ia_respond",
          "public_decision_nodes", "public_terminal_nodes", "max_private_histories"]
ANY = 2  # raise_right value meaning "either player"


def _add(acc, r):
    for i in range(6):
        acc[i] += r[i]
    acc[6] = max(acc[6], r[6])


class InfosetCounter:
    def __init__(self, copies, allow_facedown: bool):
        self.copies = tuple(copies)
        self.K = len(copies)
        self.fd = allow_facedown
        assert sum(copies) >= 2 * HAND
        self.hands = []
        for combo in itertools.combinations_with_replacement(range(self.K), HAND):
            h = [0] * self.K
            for k in combo:
                h[k] += 1
            if all(h[k] <= copies[k] for k in range(self.K)):
                self.hands.append(tuple(h))
        self.priv = lru_cache(maxsize=None)(self._priv)
        self.node = lru_cache(maxsize=None)(self._node)

    # number of (dealt hand, ordered own face-down classes) for player p, and the sum over
    # them of the number of distinct classes still in hand (= face-up card actions)
    def _priv(self, fu_p, k_p, fu_o):
        cnt = dsum = 0
        for h in self.hands:
            if any(h[i] < fu_p[i] or h[i] + fu_o[i] > self.copies[i] for i in range(self.K)):
                continue
            rem = tuple(h[i] - fu_p[i] for i in range(self.K))
            for r in self._remove_seq(rem, k_p):
                cnt += 1
                dsum += sum(1 for x in r if x)
        return cnt, dsum

    def _remove_seq(self, rem, k):
        if k == 0:
            yield rem
            return
        for c in range(self.K):
            if rem[c]:
                r = list(rem)
                r[c] -= 1
                yield from self._remove_seq(tuple(r), k - 1)

    def _after_card(self, p, fu, k, s, tricks, leader, first, stake, right):
        if first is None:
            return self.node(fu[0], fu[1], k[0], k[1], tricks, leader, s, stake, right, None, None, False)
        w = leader if first > s else (1 - leader) if s > first else TIE
        tricks = tricks + (w,)
        if hand_outcome(list(tricks)) is not None:
            return (0, 0, 0, 0, 0, 1, 0)
        nl = leader if w == TIE else w
        return self.node(fu[0], fu[1], k[0], k[1], tricks, nl, None, stake, right, None, None, False)

    def _node(self, fu0, fu1, k0, k1, tricks, leader, first, stake, right, proposed, resp, raised):
        fu, k = (fu0, fu1), (k0, k1)
        if proposed is not None:  # answering a raise
            p = resp
            c, _ = self.priv(fu[p], k[p], fu[1 - p])
            nact = 3 if proposed < TOP else 2
            acc = [0, c, 0, c * nact, 1, 1, c]  # the fold child is a terminal node
            _add(acc, self.node(fu0, fu1, k0, k1, tricks, leader, first, proposed, p, None, None, True))
            if proposed < TOP:
                _add(acc, self.node(fu0, fu1, k0, k1, tricks, leader, first, proposed, right,
                                    proposed + 1, 1 - p, False))
            return tuple(acc)
        p = leader if first is None else 1 - leader
        c, dsum = self.priv(fu[p], k[p], fu[1 - p])
        fd_ok = self.fd and len(tricks) >= 1
        can_raise = (not raised) and stake < TOP and right in (ANY, p)
        acc = [c, 0, dsum * (2 if fd_ok else 1) + (c if can_raise else 0), 0, 1, 0, c]
        if can_raise:
            _add(acc, self.node(fu0, fu1, k0, k1, tricks, leader, first, stake, right, stake + 1, 1 - p, False))
        for cls in range(self.K):
            if fu[p][cls] + fu[1 - p][cls] >= self.copies[cls]:
                continue
            nfu = list(fu)
            nfu[p] = fu[p][:cls] + (fu[p][cls] + 1,) + fu[p][cls + 1:]
            _add(acc, self._after_card(p, nfu, k, cls, tricks, leader, first, stake, right))
        if fd_ok:
            nk = list(k)
            nk[p] += 1
            _add(acc, self._after_card(p, fu, nk, FACEDOWN_STRENGTH, tricks, leader, first, stake, right))
        return tuple(acc)

    def count(self) -> dict:
        z = (0,) * self.K
        r = self.node(z, z, 0, 0, (), 0, None, 0, ANY, None, None, False)
        out = dict(zip(FIELDS, r))
        out["infosets"] = r[0] + r[1]
        out["infoset_actions"] = r[2] + r[3]
        out["memo_states"] = self.node.cache_info().currsize
        return out


def full_deck_copies(vira_rank: int) -> list[int]:
    """Class copies for the full 40-card deck given the vira's rank (0..9 = 4..3)."""
    m = (vira_rank + 1) % 10
    copies = []
    for r in range(10):
        if r != m:
            copies.append(3 if r == vira_rank else 4)
    return copies + [1, 1, 1, 1]


def mineiro_copies() -> list[int]:
    """Mineiro: one fixed game. The manilhas 7♦ A♠ 7♥ 4♣ leave 3 fours, 2 sevens, 3 aces."""
    return [3, 4, 4, 2, 4, 4, 4, 3, 4, 4] + [1, 1, 1, 1]


def main():
    from engine import RANKS
    for fd in (False, True):
        t0 = time.time()
        r = InfosetCounter(mineiro_copies(), fd).count()
        print(f"MINEIRO facedown={fd}: {r['infosets']:,} infosets (play {r['infosets_play']:,}, "
              f"respond {r['infosets_respond']:,}); {r['infoset_actions']:,} infoset-actions; "
              f"{r['public_decision_nodes']:,} public decision nodes; "
              f"{r['public_terminal_nodes']:,} public terminal nodes; "
              f"max private histories per public node {r['max_private_histories']}; "
              f"{r['memo_states']:,} memo states [{time.time() - t0:.0f}s]\n", flush=True)
    if "--mineiro-only" in sys.argv:
        return
    for fd in (False, True):
        t0 = time.time()
        tot, seen = {}, {}
        for v in range(10):
            key = tuple(full_deck_copies(v))
            if key not in seen:
                seen[key] = InfosetCounter(key, fd).count()
            res = seen[key]
            for f, x in res.items():
                tot[f] = max(tot.get(f, 0), x) if f in ("max_private_histories", "memo_states") else tot.get(f, 0) + x
            print(f"  facedown={fd} vira {RANKS[v]}: {res['infosets']:,} infosets, "
                  f"{res['public_decision_nodes']:,} public decision nodes", flush=True)
        uniq = sum(r["infosets"] for r in seen.values())
        print(f"PAULISTA facedown={fd}: total {tot['infosets']:,} infosets "
              f"(play {tot['infosets_play']:,}, respond {tot['infosets_respond']:,}); "
              f"{tot['infoset_actions']:,} infoset-actions; "
              f"{tot['public_decision_nodes']:,} public decision nodes; "
              f"max private histories per public node {tot['max_private_histories']}; "
              f"{len(seen)} distinct vira classes -> {uniq:,} infosets after merging isomorphic viras "
              f"[{time.time() - t0:.0f}s]\n", flush=True)


if __name__ == "__main__":
    main()
