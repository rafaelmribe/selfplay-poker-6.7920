"""Tests: rule scenarios, random-playout invariants, and the infoset counter vs. brute force.

Run:  python truco/test_truco.py     (or pytest truco/)
"""
import itertools
import random
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from count_infosets import InfosetCounter  # noqa: E402
from engine import (ACCEPT, FACEDOWN0, FOLD, PLAY0, RAISE, Rules, TrucoState, deal,  # noqa: E402
                    hand_outcome, parse, strength, TIE, DRAW)

V = parse("7d")  # vira 7♦ -> manilhas are the Qs: Q♦ < Q♠ < Q♥ < Q♣


def S(h0, h1, vira=V, fd=True):
    return TrucoState(vira, [[parse(c) for c in h0.split()], [parse(c) for c in h1.split()]], Rules(fd))


def play(s, *cards):
    """Play cards face up by name, alternating as the engine dictates."""
    for c in cards:
        p = s.current_player()
        s.apply(PLAY0 + s.hands[p].index(parse(c)))


def test_strength():
    assert strength(parse("Qc"), V) > strength(parse("Qh"), V) > strength(parse("Qs"), V) > strength(parse("Qd"), V)
    assert strength(parse("Qd"), V) > strength(parse("3c"), V) > strength(parse("2c"), V) > strength(parse("Ac"), V)
    assert strength(parse("Kh"), V) == strength(parse("Ks"), V)
    assert strength(parse("4c"), parse("3d")) == 13  # vira 3 -> manilha 4 (cyclic)


def test_mineiro_strength():
    order = "4c 7h As 7d 3d 2d Ad Kd Jd Qd 7c 6d 5d 4d".split()
    st = [strength(parse(c), None) for c in order]
    assert st == sorted(st, reverse=True) and len(set(st)) == len(st)
    assert strength(parse("7c"), None) == strength(parse("7s"), None)  # non-manilha 7s tie


def test_outcome_table():
    cases = {(0, 0): 0, (0, 1): None, (TIE, 1): 1, (1, TIE): 1, (TIE, TIE): None,
             (0, 1, 1): 1, (0, 1, TIE): 0, (1, 0, TIE): 1, (TIE, TIE, 0): 0, (TIE, TIE, TIE): DRAW}
    for t, want in cases.items():
        assert hand_outcome(list(t)) == want, (t, hand_outcome(list(t)), want)


def test_basic_hand():
    s = S("3c 2c 4d", "Kh Ks 5d")
    play(s, "3c", "Kh", "2c", "Ks")
    assert s.done and s.returns() == (1, -1)


def test_tie_first_then_second_decides():
    s = S("Kh 4d 5d", "Ks 3c 6d")
    play(s, "Kh", "Ks")  # tie, p0 led -> p0 leads again
    assert s.tricks == [TIE] and s.current_player() == 0
    play(s, "4d", "3c")
    assert s.done and s.returns() == (-1, 1)


def test_split_then_tie_first_winner():
    s = S("3c 4d Kh", "2c 5d Ks")
    play(s, "3c", "2c", "4d", "5d")  # p0 wins t1, p1 wins t2, p1 leads
    play(s, "Ks", "Kh")
    assert s.done and s.returns() == (1, -1)


def test_all_tied_draw():
    s = S("Kh 5d 6d", "Ks 5s 6s")
    play(s, "Kh", "Ks", "5d", "5s", "6d", "6s")
    assert s.done and s.returns() == (0, 0)


def test_betting_chain_and_rights():
    s = S("3c 2c 4d", "Kh Ks 5d")
    s.apply(RAISE)  # p0 truco
    assert s.current_player() == 1 and set(s.legal_actions()) == {RAISE, ACCEPT, FOLD}
    s.apply(RAISE)  # p1 six
    s.apply(RAISE)  # p0 nine
    s.apply(RAISE)  # p1 twelve
    assert set(s.legal_actions()) == {ACCEPT, FOLD}
    s.apply(ACCEPT)  # p0 accepts 12
    assert s.value() == 12 and s.current_player() == 0 and RAISE not in s.legal_actions()
    play(s, "3c", "Kh", "2c", "Ks")
    assert s.returns() == (12, -12)


def test_fold_pays_last_accepted():
    s = S("3c 2c 4d", "Kh Ks 5d")
    s.apply(RAISE)
    s.apply(FOLD)
    assert s.done and s.returns() == (1, -1)
    s = S("3c 2c 4d", "Kh Ks 5d")
    s.apply(RAISE)
    s.apply(RAISE)  # p1 raises to 6: accepts 3
    s.apply(FOLD)  # p0 folds -> p1 wins 3
    assert s.returns() == (-3, 3)


def test_raise_right_passes_to_accepter():
    s = S("3c 2c 4d", "Kh Ks 5d")
    s.apply(RAISE)
    s.apply(ACCEPT)  # p1 accepted 3 -> only p1 may raise
    assert RAISE not in s.legal_actions()  # p0 on turn, same turn and no right
    play(s, "3c")
    assert RAISE in s.legal_actions()  # p1's turn, holds the right
    play(s, "Kh")
    assert RAISE not in s.legal_actions()  # p0 again, no right


def test_facedown():
    s = S("3c 2c 4d", "Kh Ks 5d")
    assert all(a < FACEDOWN0 or a == RAISE for a in s.legal_actions())  # not in trick 1
    play(s, "4d", "Kh")  # p1 wins t1, leads
    s.apply(FACEDOWN0 + s.hands[1].index(parse("Ks")))
    assert "#??" in s.info_state(0) and "#K" in s.info_state(1)
    play(s, "3c")  # a face-down card loses to anything: p0 wins t2 and leads t3
    assert s.tricks == [1, 0] and s.current_player() == 0
    play(s, "2c", "5d")
    assert s.done and s.returns() == (1, -1)


def test_random_playouts():
    rng = random.Random(0)
    for fd in (False, True):
        for i in range(20000):
            s = deal(rng, Rules(fd), "mineiro" if i % 2 else "paulista")
            n = 0
            while not s.done:
                s.apply(rng.choice(s.legal_actions()))
                n += 1
                assert n < 40
            a, b = s.returns()
            assert a == -b and abs(a) in (0, 1, 3, 6, 9, 12)


def brute_force(vira, deck, fd):
    """Enumerate every deal of `deck` through the engine; collect abstract infosets."""
    strengths = sorted({strength(c, vira) for c in deck})
    cls = {c: strengths.index(strength(c, vira)) for c in deck}
    copies = [sum(cls[c] == k for c in deck) for k in range(len(strengths))]
    names = {RAISE: "R", ACCEPT: "A", FOLD: "F"}
    infosets, public_dec, public_term = {}, set(), set()

    def view(s, p):
        ev = []
        for q, a, c in s.history:
            if a in names:
                ev.append((q, names[a]))
            elif a < FACEDOWN0:
                ev.append((q, "P", cls[c]))
            else:
                ev.append((q, "D", cls[c] if q == p else None))
        return tuple(ev)

    def act_label(s, p, a):
        if a in names:
            return names[a]
        if a < FACEDOWN0:
            return ("P", cls[s.hands[p][a]])
        return ("D", cls[s.hands[p][a - FACEDOWN0]])

    def dfs(s):
        pub = view(s, -1)
        if s.done:
            public_term.add(pub)
            return
        public_dec.add(pub)
        p = s.current_player()
        key = (p, tuple(sorted(cls[c] for c in s.hands[p])), view(s, p))
        infosets.setdefault(key, set()).update(act_label(s, p, a) for a in s.legal_actions())
        for a in s.legal_actions():
            t = s.clone()
            t.apply(a)
            dfs(t)

    for h0 in itertools.combinations(deck, 3):
        rest = [c for c in deck if c not in h0]
        for h1 in itertools.combinations(rest, 3):
            dfs(TrucoState(vira, [list(h0), list(h1)], Rules(fd)))
    return copies, dict(infosets=len(infosets), infoset_actions=sum(map(len, infosets.values())),
                        public_decision_nodes=len(public_dec), public_terminal_nodes=len(public_term))


def test_counter_matches_brute_force():
    decks = [(V, "4s 4h 7c Kd Ks Qc Qd Ah"),  # Paulista: duplicate ranks + two manilhas
             (V, "5s 5h 5c 3d 3s Qh Jd"),
             (None, "4c 7d 7s 7c 3h 3s 4h Kd")]  # Mineiro: two manilhas, tying 7s
    for vira, d in decks:
        deck = [parse(c) for c in d.split()]
        for fd in (False, True):
            copies, bf = brute_force(vira, deck, fd)
            ct = InfosetCounter(copies, fd).count()
            for f, x in bf.items():
                assert ct[f] == x, (d, fd, f, ct[f], x)
            print(f"  deck [{d}] facedown={fd}: {bf['infosets']:,} infosets, "
                  f"{bf['public_decision_nodes']:,} public nodes - counter matches")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
