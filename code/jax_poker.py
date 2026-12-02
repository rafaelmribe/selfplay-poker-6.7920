"""Kuhn and Leduc poker in pure JAX (jit/vmap-able), matching OpenSpiel exactly.

Observations are bit-for-bit OpenSpiel's information_state_tensor, so a network trained here can be
evaluated with OpenSpiel's exact exploitability. Equivalence is checked in test_jax_poker.py.

All chance events are sampled in reset() (the public card is hidden until round 2), which gives the same
distribution as OpenSpiel's sequential dealing.

State is a dict of arrays; every function works on a single game and is vmapped by the caller.
"""
from functools import partial

import jax
import jax.numpy as jnp


# ======================================================================================= Kuhn
class Kuhn:
    """Cards 0 < 1 < 2, ante 1, bet 1. Actions: 0 = pass/check/fold, 1 = bet/call.
    Info tensor (11): player(2) | private card(3) | 3 action slots x {pass, bet}."""
    name = "kuhn_poker"
    num_actions = 2
    obs_dim = 11
    max_len = 3

    @staticmethod
    def reset(key):
        cards = jax.random.permutation(key, 3)[:2]
        return dict(cards=cards, seq=jnp.zeros((3, 2), bool), t=jnp.int32(0),
                    done=jnp.bool_(False), returns=jnp.zeros(2))

    @staticmethod
    def current_player(s):
        return s["t"] % 2

    @staticmethod
    def obs(s):
        p = Kuhn.current_player(s)
        return jnp.concatenate([jax.nn.one_hot(p, 2), jax.nn.one_hot(s["cards"][p], 3),
                                s["seq"].reshape(-1).astype(jnp.float32)])

    @staticmethod
    def legal_mask(s):
        return jnp.ones(2, bool)

    @staticmethod
    def step(s, a):
        t = s["t"]
        seq = s["seq"].at[t, a].set(True)
        acts = jnp.argmax(seq, axis=1)          # 0 pass, 1 bet (only valid for slots < t+1)
        a0, a1 = acts[0], acts[1]
        winner_hi = jnp.where(s["cards"][0] > s["cards"][1], 0, 1)
        # Terminal histories: pp, bp, bb (t=1); pbp, pbb (t=2)
        done = jnp.where(t == 1, ~((a0 == 0) & (a1 == 1)), t == 2)
        # payoff to player 0
        showdown1 = jnp.where(winner_hi == 0, 1.0, -1.0)
        showdown2 = 2 * showdown1
        r_t1 = jnp.select([(a0 == 0) & (a1 == 0), (a0 == 1) & (a1 == 0), (a0 == 1) & (a1 == 1)],
                          [showdown1, 1.0, showdown2], 0.0)
        r_t2 = jnp.where(a == 0, -1.0, showdown2)  # p,b then fold (P0 loses 1) or call (showdown 2)
        r0 = jnp.where(t == 1, r_t1, r_t2)
        r0 = jnp.where(done, r0, 0.0)
        return dict(cards=s["cards"], seq=seq, t=t + 1, done=done,
                    returns=jnp.stack([r0, -r0]))


# ======================================================================================= Leduc
class Leduc:
    """OpenSpiel leduc_poker: 6 cards (3 ranks x 2 suits, rank = card // 2), ante 1, raise 2 then 4,
    at most 2 raises per round, player 0 acts first in both rounds. Actions: 0 fold, 1 call, 2 raise.
    Info tensor (30): player(2) | private(6) | public(6) | round1 4 slots x {call, raise} | round2 same."""
    name = "leduc_poker"
    num_actions = 3
    obs_dim = 30
    max_len = 8

    @staticmethod
    def reset(key):
        cards = jax.random.permutation(key, 6)[:3]  # P0 private, P1 private, public
        return dict(cards=cards, seq=jnp.zeros((2, 4, 2), bool), round=jnp.int32(0),
                    slot=jnp.int32(0), player=jnp.int32(0), raises=jnp.int32(0),
                    contrib=jnp.ones(2, jnp.int32), done=jnp.bool_(False), returns=jnp.zeros(2))

    @staticmethod
    def current_player(s):
        return s["player"]

    @staticmethod
    def obs(s):
        p = s["player"]
        pub = jnp.where(s["round"] == 1, jax.nn.one_hot(s["cards"][2], 6), jnp.zeros(6))
        return jnp.concatenate([jax.nn.one_hot(p, 2), jax.nn.one_hot(s["cards"][p], 6), pub,
                                s["seq"].reshape(-1).astype(jnp.float32)])

    @staticmethod
    def legal_mask(s):
        facing_bet = s["contrib"][s["player"]] < s["contrib"][1 - s["player"]]
        return jnp.stack([facing_bet, jnp.bool_(True), s["raises"] < 2])

    @staticmethod
    def _showdown(cards):
        r = cards // 2
        pair0, pair1 = r[0] == r[2], r[1] == r[2]
        win0 = pair0 | (~pair1 & (r[0] > r[1]))
        win1 = pair1 | (~pair0 & (r[1] > r[0]))
        return jnp.where(win0, 1.0, jnp.where(win1, -1.0, 0.0))  # +1 if P0 wins

    @staticmethod
    def step(s, a):
        p, rd, slot = s["player"], s["round"], s["slot"]
        opp = 1 - p
        raise_amt = jnp.where(rd == 0, 2, 4)
        contrib = s["contrib"]
        contrib = jnp.where(a == 1, contrib.at[p].set(contrib[opp]), contrib)
        contrib = jnp.where(a == 2, contrib.at[p].set(contrib[opp] + raise_amt), contrib)
        seq = s["seq"]
        seq = jnp.where(a >= 1, seq.at[rd, jnp.minimum(slot, 3), a - 1].set(True), seq)
        folded = a == 0
        round_over = (a == 1) & (slot > 0)
        game_over = folded | (round_over & (rd == 1))
        # payoffs to P0
        fold_r0 = jnp.where(p == 0, -contrib[0], contrib[1]).astype(jnp.float32)
        sd = Leduc._showdown(s["cards"]) * contrib[0]
        r0 = jnp.where(folded, fold_r0, sd)
        r0 = jnp.where(game_over, r0, 0.0)
        next_round = round_over & (rd == 0)
        return dict(
            cards=s["cards"], seq=seq,
            round=jnp.where(next_round, 1, rd),
            slot=jnp.where(next_round, 0, slot + 1),
            player=jnp.where(next_round, 0, opp),
            raises=jnp.where(next_round, 0, s["raises"] + (a == 2)),
            contrib=contrib, done=game_over, returns=jnp.stack([r0, -r0]))


# ======================================================================================= von Neumann
def make_vn(bet=2.0):
    class VNPokerJax:
        """Von Neumann poker with continuous hands x, y ~ U[0,1], ante 1, bet size `bet`.
        P1: 0 = check (showdown for 1), 1 = bet. P2 (only after a bet): 0 = fold, 1 = call (showdown for 1+bet).
        Observation (3): [is P1, is P2, own hand]."""
        name = f"vn_poker_B{bet:g}"
        num_actions = 2
        obs_dim = 3
        max_len = 2
        B = bet

        @staticmethod
        def reset(key):
            hands = jax.random.uniform(key, (2,))
            return dict(hands=hands, t=jnp.int32(0), done=jnp.bool_(False), returns=jnp.zeros(2))

        @staticmethod
        def current_player(s):
            return s["t"]

        @staticmethod
        def obs(s):
            p = s["t"]
            return jnp.concatenate([jax.nn.one_hot(p, 2), s["hands"][p][None]])

        @staticmethod
        def legal_mask(s):
            return jnp.ones(2, bool)

        @staticmethod
        def step(s, a):
            sgn = jnp.sign(s["hands"][0] - s["hands"][1])
            t = s["t"]
            # t == 0: P1 acts. check -> showdown 1; bet -> P2 to act.
            # t == 1: P2 acts. fold -> P1 +1; call -> showdown 1 + bet.
            done = jnp.where(t == 0, a == 0, True)
            r0 = jnp.where(t == 0, sgn, jnp.where(a == 0, 1.0, sgn * (1 + bet)))
            r0 = jnp.where(done, r0, 0.0)
            return dict(hands=s["hands"], t=t + 1, done=done, returns=jnp.stack([r0, -r0]))

    return VNPokerJax


GAMES = {"kuhn_poker": Kuhn, "leduc_poker": Leduc}


def get_game(name):
    """'kuhn_poker', 'leduc_poker', 'vn_poker' (bet 2) or 'vn_poker_B<bet>', e.g. 'vn_poker_B1'."""
    if name.startswith("vn_poker"):
        return make_vn(float(name.split("_B")[1]) if "_B" in name else 2.0)
    return GAMES[name]
