"""Heads-up limit Texas Hold'em (OpenSpiel universal_poker): baseline bots and duplicate evaluation.

Exact exploitability is out of reach here, so agents are compared head-to-head in milli-big-blinds
per hand (mbb/h). Duplicate format: every deal is played twice with the seats swapped and the same
cards, which removes most of the card-luck variance.
"""
import numpy as np
import pyspiel
import torch

HULHE_PARAMS = dict(betting="limit", numPlayers=2, numRounds=4, blind="10 5",
                    raiseSize="10 10 20 20", firstPlayer="2 1 1 1", maxRaises="3 4 4 4",
                    numSuits=4, numRanks=13, numHoleCards=2, numBoardCards="0 3 1 1",
                    stack="20000 20000")
BIG_BLIND = 10
FOLD, CALL, RAISE = 0, 1, 2  # universal_poker action ids in limit betting


def load_hulhe():
    return pyspiel.load_game("universal_poker", HULHE_PARAMS)


# ---------------------------------------------------------------- agents
# An agent maps a list of (state, player) to a list of actions (batched for neural nets).
class RandomAgent:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, states, players):
        return [int(self.rng.choice(s.legal_actions())) for s in states]


class FixedAgent:
    """'call' = calling station (never folds, never raises); 'raise' = maniac (raises when allowed)."""

    def __init__(self, style):
        self.name, self.style = style, style

    def act(self, states, players):
        out = []
        for s in states:
            legal = s.legal_actions()
            pref = [RAISE, CALL] if self.style == "raise" else [CALL]
            out.append(next(a for a in pref if a in legal))
        return out


def betting_round(state):
    """0 = preflop, 1 = flop, 2 = turn, 3 = river."""
    s = str(state)
    i = s.index("Round: ") + 7
    return int(s[i])


class RuleAgent:
    """Held-out rule bots (never used in training), each with a different kind of aggression. None ever folds.
    raise_pre : raises preflop, then only checks/calls      (preflop aggression)
    bet_flop  : checks/calls preflop, raises on the flop, then checks/calls   (flop c-bet style)
    raise_late: checks/calls until the turn, then raises on turn and river   (late aggression)
    aggro70   : raises 70% of the time when allowed, otherwise checks/calls   (noisy maniac)"""
    STYLES = ("raise_pre", "bet_flop", "raise_late", "aggro70")

    def __init__(self, style, seed=0):
        assert style in self.STYLES
        self.name, self.style = style, style
        self.rng = np.random.default_rng(seed)

    def _wants_raise(self, rnd):
        if self.style == "raise_pre":
            return rnd == 0
        if self.style == "bet_flop":
            return rnd == 1
        if self.style == "raise_late":
            return rnd >= 2
        return self.rng.random() < 0.7

    def act(self, states, players):
        out = []
        for s in states:
            legal = s.legal_actions()
            out.append(RAISE if RAISE in legal and self._wants_raise(betting_round(s)) else CALL)
        return out


class NetAgent:
    """Wraps a poker_rl.PolicyValueNet. greedy=False samples from the policy."""

    def __init__(self, net, name="net", greedy=False, seed=0):
        self.net, self.name, self.greedy = net, name, greedy
        self.rng = np.random.default_rng(seed)

    def act(self, states, players):
        n_act = self.net.pi.out_features
        obs = torch.tensor(np.array([s.information_state_tensor(p) for s, p in zip(states, players)]),
                           dtype=torch.float32)
        mask = torch.tensor(np.array([s.legal_actions_mask(p)[:n_act] for s, p in zip(states, players)]),
                            dtype=torch.bool)
        with torch.no_grad():
            pr = torch.softmax(self.net(obs, mask)[0], -1).numpy().astype(np.float64)
        if self.greedy:
            return list(pr.argmax(1))
        pr /= pr.sum(1, keepdims=True)
        return list((pr.cumsum(1) > self.rng.random((len(states), 1))).argmax(1))


# ---------------------------------------------------------------- evaluation
def _play(game, seat_agents, deal_seeds):
    """Play one game per deal seed, in lockstep. seat_agents[p] plays seat p. Returns seat-0 payoffs."""
    states = [game.new_initial_state() for _ in deal_seeds]
    rngs = [np.random.default_rng(int(s)) for s in deal_seeds]
    active = list(range(len(states)))
    while active:
        by_player = {0: [], 1: []}
        still = []
        for i in active:
            s = states[i]
            while s.is_chance_node():
                acts, probs = zip(*s.chance_outcomes())
                s.apply_action(int(rngs[i].choice(acts, p=probs)))
            if not s.is_terminal():
                still.append(i)
                by_player[s.current_player()].append(i)
        active = still
        for p, idxs in by_player.items():
            if idxs:
                acts = seat_agents[p].act([states[i] for i in idxs], [p] * len(idxs))
                for i, a in zip(idxs, acts):
                    states[i].apply_action(int(a))
    return np.array([s.returns()[0] for s in states])


def duplicate_match(game, agent_a, agent_b, n_deals=5000, seed=0):
    """Returns (mean mbb/hand won by agent_a, standard error)."""
    deal_seeds = np.random.default_rng(seed).integers(0, 2**31, size=n_deals)
    a_first = _play(game, [agent_a, agent_b], deal_seeds)
    a_second = -_play(game, [agent_b, agent_a], deal_seeds)
    per_deal = (a_first + a_second) / 2 / BIG_BLIND * 1000
    return float(per_deal.mean()), float(per_deal.std() / np.sqrt(n_deals))


def baseline_evaluator(game, n_deals=2000):
    """Evaluator for poker_rl.run_ppo_selfplay: mbb/h of the current net vs. fixed bots."""
    bots = [RandomAgent(1), FixedAgent("call"), FixedAgent("raise")]

    def evaluate(net):
        me = NetAgent(net)
        return {f"vs_{b.name}": duplicate_match(game, me, b, n_deals)[0] for b in bots}
    return evaluate


if __name__ == "__main__":
    g = load_hulhe()
    bots = [RandomAgent(0), FixedAgent("call"), FixedAgent("raise")]
    print("mbb/hand of row bot vs column bot (duplicate, 5000 deals):")
    for a in bots:
        row = []
        for b in bots:
            m, se = duplicate_match(g, a, b, 5000)
            row.append(f"{m:8.0f} ±{se:4.0f}")
        print(f"  {a.name:7s}", " | ".join(row))
