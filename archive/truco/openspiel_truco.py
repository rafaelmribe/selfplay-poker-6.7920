"""The raw (unabstracted) Truco engine as an OpenSpiel Python game, for independent checks.

Parameters: deck (space-separated cards; default: full 40-card deck minus the vira),
vira ('' = Mineiro), facedown (bool). Chance deals player 0's 3 cards, then player 1's,
each as one chance outcome (index into the combinations of the deck).
"""
from __future__ import annotations

import itertools
import math
import sys

import numpy as np
import pyspiel

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from engine import NUM_ACTIONS, Rules, TrucoState, card_str, parse  # noqa: E402

_GAME_TYPE = pyspiel.GameType(
    short_name="python_truco",
    long_name="Python heads-up Truco (one hand)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=2,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=False,
    provides_observation_tensor=False,
    parameter_specification={"deck": "", "vira": "", "facedown": False},
)


class _Data:
    """Game data kept outside the pyspiel objects (OpenSpiel copies states without our __init__)."""

    def __init__(self, deck, vira, facedown):
        self.vira = parse(vira) if vira else None
        self.deck = [parse(c) for c in deck.split()] if deck else [c for c in range(40) if c != self.vira]
        self.rules = Rules(bool(facedown))
        self.combos = list(itertools.combinations(sorted(self.deck), 3))


_DATA: dict[tuple, _Data] = {}


class TrucoGame(pyspiel.Game):
    def __init__(self, params=None):
        params = params or {}
        key = (params.get("deck", ""), params.get("vira", ""), bool(params.get("facedown", False)))
        if key not in _DATA:
            _DATA[key] = _Data(*key)
        self.key = key
        d = _DATA[key]
        self.vira, self.deck, self.rules, self.combos = d.vira, d.deck, d.rules, d.combos
        info = pyspiel.GameInfo(num_distinct_actions=NUM_ACTIONS, max_chance_outcomes=len(self.combos),
                                num_players=2, min_utility=-12.0, max_utility=12.0, utility_sum=0.0,
                                max_game_length=40)
        super().__init__(_GAME_TYPE, info, params)

    def new_initial_state(self):
        return TrucoOSState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return _InfoStateObserver()


class TrucoOSState(pyspiel.State):
    def __init__(self, game):
        super().__init__(game)
        self.key = game.key
        self.dealt: list[tuple[int, ...]] = []
        self.engine: TrucoState | None = None

    def current_player(self):
        if self.engine is None:
            return pyspiel.PlayerId.CHANCE
        if self.engine.done:
            return pyspiel.PlayerId.TERMINAL
        return self.engine.current_player()

    @property
    def g(self):
        return _DATA[self.key]

    def chance_outcomes(self):
        used = set(itertools.chain.from_iterable(self.dealt))
        ok = [i for i, c in enumerate(self.g.combos) if not used.intersection(c)]
        return [(i, 1.0 / len(ok)) for i in ok]

    def _legal_actions(self, player):
        return sorted(self.engine.legal_actions())

    def _apply_action(self, action):
        if self.engine is None:
            self.dealt.append(self.g.combos[action])
            if len(self.dealt) == 2:
                self.engine = TrucoState(self.g.vira, [list(self.dealt[0]), list(self.dealt[1])], self.g.rules)
        else:
            self.engine.apply(action)

    def _action_to_string(self, player, action):
        if player == pyspiel.PlayerId.CHANCE:
            return "deal " + " ".join(card_str(c) for c in self.g.combos[action])
        return ["play0", "play1", "play2", "down0", "down1", "down2", "raise", "accept", "fold"][action]

    def is_terminal(self):
        return self.engine is not None and self.engine.done

    def returns(self):
        if not self.is_terminal():
            return [0.0, 0.0]
        a, b = self.engine.returns()
        return [float(a), float(b)]

    def __str__(self):
        return str(self.engine) if self.engine else f"dealing {self.dealt}"


class _InfoStateObserver:
    """Perfect-recall information state string = engine.info_state(player)."""

    def __init__(self):
        self.tensor = np.zeros(0, np.float32)
        self.dict = {}

    def set_from(self, state, player):
        pass

    def string_from(self, state, player):
        return state.engine.info_state(player) if state.engine else f"p{player} dealing"


pyspiel.register_game(_GAME_TYPE, TrucoGame)


def load(deck: str = "", vira: str = "", facedown: bool = False):
    return pyspiel.load_game("python_truco", {"deck": deck, "vira": vira, "facedown": facedown})


def num_deals(game) -> int:
    n = len(game.deck)
    return math.comb(n, 3) * math.comb(n - 3, 3)
