"""Von Neumann poker on a discretized hand grid, with exact values and best responses.

Rules: each player antes 1 and draws a private hand uniformly in [0, 1].
P1 checks (showdown for the pot of 2) or bets B. After a bet, P2 folds (P1 wins the ante)
or calls (showdown for 1 + B each). Higher hand wins; ties split.

A policy pair is (p, q): p[i] = P(P1 bets | hand bin i), q[j] = P(P2 calls a bet | hand bin j).
All values are from P1's point of view, per hand (exact expectation over the grid).

Closed-form equilibrium (Ferguson & Ferguson): P1 bets iff x < a or x > b, P2 calls iff y > c,
  a = B / ((B+1)(B+4)),  b = (B^2 + 4B + 2) / ((B+1)(B+4)),  c = B(B+3) / ((B+1)(B+4)),
  value = a.  For B = 2: a = 1/9, b = 7/9, c = 5/9, value = 1/9.
"""
import numpy as np


class VNPoker:
    def __init__(self, n=200, bet=2.0):
        self.n, self.B = n, bet
        self.hands = (np.arange(n) + 0.5) / n
        # S[i, j] = sign(x_i - y_j): +1 if P1 wins showdown, -1 if loses, 0 tie.
        self.S = np.sign(self.hands[:, None] - self.hands[None, :])

    # ---- exact quantities -------------------------------------------------
    def value(self, p, q):
        B, S = self.B, self.S
        check = S
        bet = (1 - q)[None, :] * 1.0 + q[None, :] * (1 + B) * S
        return float(np.mean((1 - p)[:, None] * check + p[:, None] * bet))

    def p1_action_values(self, q):
        """Per-hand expected payoff of check / bet for P1 (averaged over P2 hands)."""
        B, S = self.B, self.S
        v_check = S.mean(axis=1)
        v_bet = ((1 - q)[None, :] + q[None, :] * (1 + B) * S).mean(axis=1)
        return v_check, v_bet

    def p2_action_values(self, p):
        """Per-hand payoff of fold / call for P2 (P2's own utility), weighted by P1's bet reach."""
        B, S = self.B, self.S
        v_fold = -(p[:, None] * 1.0).mean(axis=0) * np.ones(self.n)
        v_call = -(p[:, None] * (1 + B) * S).mean(axis=0)
        return v_fold, v_call

    def best_response_values(self, p, q):
        """(value of P1 best-responding to q, value when P2 best-responds to p), P1's view."""
        vc, vb = self.p1_action_values(q)
        br1 = float(np.mean(np.maximum(vc, vb)))
        vf, vk = self.p2_action_values(p)
        # P2 best-responds per hand; P1's value = check part + bet part under P2's best response.
        check_part = float(np.mean((1 - p)[:, None] * self.S))
        br2 = check_part - float(np.mean(np.maximum(vf, vk)))
        return br1, br2

    def exploitability(self, p, q):
        """NashConv / 2 (OpenSpiel's convention for 2-player zero-sum)."""
        br1, br2 = self.best_response_values(p, q)
        return 0.5 * (br1 - br2)

    # ---- closed form ------------------------------------------------------
    def equilibrium(self):
        B = self.B
        a = B / ((B + 1) * (B + 4))
        b = (B * B + 4 * B + 2) / ((B + 1) * (B + 4))
        c = B * (B + 3) / ((B + 1) * (B + 4))
        p = ((self.hands < a) | (self.hands > b)).astype(float)
        q = (self.hands > c).astype(float)
        return p, q, dict(a=a, b=b, c=c, value=a)
