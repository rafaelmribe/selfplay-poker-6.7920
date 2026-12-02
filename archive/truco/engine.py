"""Heads-up Truco (Paulista or Mineiro), one hand (no match score, no mao de onze).

Variants: Paulista (vira + rotating manilhas, below) or Mineiro (fixed manilhas, no vira):
  Mineiro   manilhas 4♣ (zap) > 7♥ (copas) > A♠ (espadilha) > 7♦ (pica-fumo); then
            3 > 2 > A > K > J > Q > 7 > 6 > 5 > 4. Pass vira=None. Everything else is shared.
  (Mineiro is usually scored 2 / 4 / 6 / ... per hand; we keep 1 / 3 / 6 / 9 / 12 for both.
  Only the ratios of the stakes matter for one hand, so change STAKES if you want the exact schedule.)

Ruleset (every choice that varies regionally is listed here):
  Deck      40 cards: ranks 4 5 6 7 Q J K A 2 3 (low -> high), suits ♦ ♠ ♥ ♣.
  Vira      one card turned face up. The manilha rank is the next rank after the vira's
            (cyclic: vira 3 -> manilhas are the 4s). Manilhas beat every other card and are
            ordered by suit: ♦ (pica-fumo) < ♠ (espadilha) < ♥ (copas) < ♣ (zap).
            Non-manilha cards of the same rank tie, whatever their suits.
  Deal      3 cards each. Player 0 is "mao": leads the first trick.
  Tricks    best of three. The trick winner leads the next trick; after a tied trick the
            player who led it leads again.
  Winner    - two tricks won -> win.
            - tie in trick 1 -> the winner of trick 2 wins (if trick 2 also ties, trick 3 decides).
            - trick 1 won, trick 2 tied -> trick-1 winner wins.
            - tricks split 1-1, trick 3 tied -> trick-1 winner wins.
            - all three tied -> nobody scores (payoff 0).
  Betting   the hand is worth 1. On your card turn, before playing, you may raise
            (truco -> 3, then 6, 9, 12). The opponent answers: accept, fold (raiser wins the
            last accepted value), or re-raise (which accepts the current proposal). After a
            raise is accepted, only the player who accepted may raise next, and the player on
            turn must now play a card (no second raise in the same turn).
  Face-down (optional, `allow_facedown`) from trick 2 on, a card may be played face down:
            it loses to any face-up card; two face-down cards tie. The opponent never sees it.
  Payoff    zero-sum: winner +value, loser -value (points).

Actions (fixed size 9, convenient for RL): 0-2 play hand slot face up, 3-5 play slot face
down, 6 raise (truco / re-raise), 7 accept, 8 fold. Slots are the dealt cards sorted by strength.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

RANKS = ["4", "5", "6", "7", "Q", "J", "K", "A", "2", "3"]
SUITS = ["♦", "♠", "♥", "♣"]
STAKES = (1, 3, 6, 9, 12)
TOP = len(STAKES) - 1
PLAY0, FACEDOWN0, RAISE, ACCEPT, FOLD = 0, 3, 6, 7, 8
NUM_ACTIONS = 9
FACEDOWN_STRENGTH = -1
TIE = -1
DRAW = 2  # hand outcome: nobody scores


def make_card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def rank_of(c: int) -> int:
    return c // 4


def suit_of(c: int) -> int:
    return c % 4


def card_str(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]


def parse(s: str) -> int:
    """'7♦' or '7d' -> card id (suit letters d s h c also accepted)."""
    suit = {"d": 0, "s": 1, "h": 2, "c": 3, "♦": 0, "♠": 1, "♥": 2, "♣": 3}[s[-1]]
    return make_card(RANKS.index(s[:-1].upper()), suit)


def manilha_rank(vira: int) -> int:
    return (rank_of(vira) + 1) % 10


# Mineiro fixed manilhas: card id -> strength (pica-fumo 7♦ < espadilha A♠ < copas 7♥ < zap 4♣)
MINEIRO_MANILHAS = {make_card(3, 0): 10, make_card(7, 1): 11, make_card(3, 2): 12, make_card(0, 3): 13}


def strength(c: int, vira: int | None) -> int:
    """Higher beats lower; equal ties. Manilhas are 10..13, others their rank index 0..9.
    vira=None means Mineiro (fixed manilhas)."""
    if vira is None:
        return MINEIRO_MANILHAS.get(c, rank_of(c))
    return 10 + suit_of(c) if rank_of(c) == manilha_rank(vira) else rank_of(c)


def hand_outcome(tricks) -> int | None:
    """Hand winner (0/1), DRAW, or None if undecided. `tricks` holds 0, 1 or TIE per trick."""
    for p in (0, 1):
        if sum(t == p for t in tricks) >= 2:
            return p
    if len(tricks) == 2:
        a, b = tricks
        if a == TIE and b != TIE:
            return b
        if a != TIE and b == TIE:
            return a
        return None
    if len(tricks) == 3:
        if tricks[2] != TIE:
            return tricks[2]
        return tricks[0] if tricks[0] != TIE else DRAW
    return None


@dataclass(frozen=True)
class Rules:
    allow_facedown: bool = True


class TrucoState:
    def __init__(self, vira: int | None, hands, rules: Rules = Rules()):
        self.vira, self.rules = vira, rules
        self.hands = [sorted(h, key=lambda c: (strength(c, vira), c)) for h in hands]
        self.used = [[False] * 3, [False] * 3]
        self.tricks: list[int] = []
        self.leader = 0
        self.trick_cards: list[tuple[int, int]] = []  # (player, strength) in the current trick
        self.stake_idx = 0
        self.raise_right: int | None = None  # None: either player may raise
        self.proposed: int | None = None  # pending raise level (index into STAKES)
        self.responder: int | None = None
        self.raised_this_turn = False
        self.to_move = 0
        self.done = False
        self.payoff0 = 0  # payoff of player 0 once done
        self.history: list[tuple[int, int, int | None]] = []  # (player, action, card or None)

    # --- queries ---------------------------------------------------------------
    def current_player(self) -> int:
        return self.responder if self.proposed is not None else self.to_move

    def legal_actions(self) -> list[int]:
        if self.done:
            return []
        if self.proposed is not None:
            return [RAISE, ACCEPT, FOLD] if self.proposed < TOP else [ACCEPT, FOLD]
        p = self.to_move
        acts = [PLAY0 + i for i in range(3) if not self.used[p][i]]
        if self.rules.allow_facedown and self.tricks:
            acts += [FACEDOWN0 + i for i in range(3) if not self.used[p][i]]
        if not self.raised_this_turn and self.stake_idx < TOP and self.raise_right in (None, p):
            acts.append(RAISE)
        return acts

    def returns(self) -> tuple[int, int]:
        return self.payoff0, -self.payoff0

    def value(self) -> int:
        return STAKES[self.stake_idx]

    def info_state(self, p: int) -> str:
        """Everything player p has observed: vira, own cards, public actions, own face-down cards."""
        names = {RAISE: "R", ACCEPT: "A", FOLD: "F"}
        ev = []
        for q, a, c in self.history:
            if a in names:
                ev.append(f"{q}{names[a]}")
            elif a < FACEDOWN0:
                ev.append(f"{q}:{card_str(c)}")
            else:
                ev.append(f"{q}:#{card_str(c)}" if q == p else f"{q}:#??")
        hand = " ".join(card_str(c) for c in self.hands[p])
        vira = "mineiro" if self.vira is None else f"vira {card_str(self.vira)}"
        return f"p{p} {vira} | {hand} | {' '.join(ev)}"

    # --- dynamics --------------------------------------------------------------
    def clone(self) -> "TrucoState":
        s = object.__new__(TrucoState)
        s.__dict__.update(self.__dict__)
        s.used = [self.used[0][:], self.used[1][:]]
        s.tricks, s.trick_cards, s.history = self.tricks[:], self.trick_cards[:], self.history[:]
        return s

    def _finish(self, outcome: int) -> None:
        self.done = True
        self.payoff0 = 0 if outcome == DRAW else (self.value() if outcome == 0 else -self.value())

    def apply(self, a: int) -> None:
        assert a in self.legal_actions(), (a, self.legal_actions())
        p = self.current_player()
        if self.proposed is not None:  # answering a raise
            self.history.append((p, a, None))
            if a == ACCEPT:
                self.stake_idx, self.raise_right = self.proposed, p
                self.proposed = self.responder = None
                self.raised_this_turn = True
            elif a == FOLD:
                self._finish(1 - p)
            else:  # re-raise: accepts the current proposal
                self.stake_idx = self.proposed
                self.proposed += 1
                self.responder = 1 - p
            return
        if a == RAISE:
            self.history.append((p, a, None))
            self.proposed, self.responder = self.stake_idx + 1, 1 - p
            return
        facedown = a >= FACEDOWN0
        slot = a - (FACEDOWN0 if facedown else PLAY0)
        c = self.hands[p][slot]
        self.used[p][slot] = True
        self.history.append((p, a, c))
        self.trick_cards.append((p, FACEDOWN_STRENGTH if facedown else strength(c, self.vira)))
        self.raised_this_turn = False
        if len(self.trick_cards) == 1:
            self.to_move = 1 - p
            return
        (p1, s1), (p2, s2) = self.trick_cards
        w = p1 if s1 > s2 else p2 if s2 > s1 else TIE
        self.tricks.append(w)
        self.trick_cards = []
        out = hand_outcome(self.tricks)
        if out is not None:
            self._finish(out)
            return
        self.leader = self.to_move = p1 if w == TIE else w

    def __str__(self) -> str:
        vira = "mineiro" if self.vira is None else f"vira {card_str(self.vira)}"
        return (f"{vira} | p0 {[card_str(c) for c in self.hands[0]]} "
                f"p1 {[card_str(c) for c in self.hands[1]]} | tricks {self.tricks} "
                f"stake {self.value()} | done {self.done} payoff0 {self.payoff0}")


def deal(rng: random.Random, rules: Rules = Rules(), variant: str = "paulista") -> TrucoState:
    if variant == "mineiro":
        cards = rng.sample(range(40), 6)
        return TrucoState(None, [cards[0:3], cards[3:6]], rules)
    cards = rng.sample(range(40), 7)
    return TrucoState(cards[0], [cards[1:4], cards[4:7]], rules)
