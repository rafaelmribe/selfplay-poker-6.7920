"""Shared code for the OpenSpiel poker experiments (Kuhn, Leduc, ...).

- exact exploitability of any callable policy (via OpenSpiel's C++ best response)
- runners for CFR+, MMD (tabular), NFSP and Deep CFR (OpenSpiel PyTorch)
- our own self-play PPO with two optional fixes: an opponent pool of past snapshots and an
  MMD-style "magnet" KL penalty toward a slowly refreshed past policy.

Every runner returns a dict of curves: {"x": [...], "x_label": str, "expl": [...], "time": [...], ...}.
"""
import copy
import os
import time

import numpy as np
import pyspiel
import torch
import torch.nn as nn
from open_spiel.python import policy as os_policy
from open_spiel.python import rl_environment
from open_spiel.python.algorithms import cfr, exploitability, mmd_dilated


# ---------------------------------------------------------------- evaluation
def exploitability_of(game, prob_fn):
    """prob_fn(state) -> {action: prob}. Returns NashConv/2 (OpenSpiel convention)."""
    tab = os_policy.tabular_policy_from_callable(game, prob_fn)
    return pyspiel.exploitability(game, os_policy.python_policy_to_pyspiel_policy(tab)), tab


def tabular_exploitability(game, tab):
    return pyspiel.exploitability(game, os_policy.python_policy_to_pyspiel_policy(tab))


# ---------------------------------------------------------------- tabular references
def run_cfr_plus(game, iters, eval_every):
    solver = cfr.CFRPlusSolver(game)
    out = {"x": [], "expl": [], "time": [], "x_label": "iterations"}
    t0 = time.time()
    for i in range(1, iters + 1):
        solver.evaluate_and_update_policy()
        if i % eval_every == 0:
            out["x"].append(i)
            out["expl"].append(exploitability.exploitability(game, solver.average_policy()))
            out["time"].append(time.time() - t0)
    return out


def run_mmd(game, iters, eval_every, alpha=0.01, stepsize=0.5):  # tuned by a small sweep
    solver = mmd_dilated.MMDDilatedEnt(game, alpha=alpha, stepsize=stepsize)
    out = {"x": [], "expl": [], "time": [], "x_label": "iterations"}
    t0 = time.time()
    for i in range(1, iters + 1):
        solver.update_sequences()
        if i % eval_every == 0:
            out["x"].append(i)
            out["expl"].append(exploitability.exploitability(game, solver.get_policies()))
            out["time"].append(time.time() - t0)
    return out


# ---------------------------------------------------------------- NFSP
def run_nfsp(game_name, episodes, eval_every, hidden=128, seed=0):
    from open_spiel.python.pytorch import nfsp

    env = rl_environment.Environment(game_name)
    env.seed(seed)
    game = env.game
    info_size = env.observation_spec()["info_state"][0]
    n_act = env.action_spec()["num_actions"]
    agents = [
        nfsp.NFSP(p, state_representation_size=info_size, num_actions=n_act,
                  hidden_layers_sizes=[hidden], reservoir_buffer_capacity=int(2e6),
                  anticipatory_param=0.1, batch_size=128, rl_learning_rate=0.01,
                  sl_learning_rate=0.01, min_buffer_size_to_learn=1000, learn_every=64,
                  replay_buffer_capacity=int(2e5), epsilon_start=0.06, epsilon_end=0.001,
                  epsilon_decay_duration=episodes * 4, update_target_network_every=19200,
                  seed=seed + p)
        for p in range(2)
    ]

    def avg_probs(state):
        p = state.current_player()
        legal = state.legal_actions(p)
        obs = {"info_state": [None, None], "legal_actions": [None, None], "current_player": p}
        obs["info_state"][p] = state.information_state_tensor(p)
        obs["legal_actions"][p] = legal
        ts = rl_environment.TimeStep(observations=obs, rewards=None, discounts=None, step_type=None)
        with agents[p].temp_mode_as(nfsp.MODE.AVERAGE_POLICY):
            probs = agents[p].step(ts, is_evaluation=True).probs
        return {a: float(probs[a]) for a in legal}

    out = {"x": [], "expl": [], "time": [], "x_label": "episodes"}
    t0 = time.time()
    for ep in range(1, episodes + 1):
        ts = env.reset()
        while not ts.last():
            ts = env.step([agents[ts.observations["current_player"]].step(ts).action])
        for a in agents:
            a.step(ts)
        if ep % eval_every == 0:
            e, _ = exploitability_of(game, avg_probs)
            out["x"].append(ep)
            out["expl"].append(e)
            out["time"].append(time.time() - t0)
    return out


# ---------------------------------------------------------------- Deep CFR
def run_deep_cfr(game, iteration_budgets, traversals=100, seed=0):
    """Deep CFR only exposes its final policy, so we run it once per budget."""
    from open_spiel.python.pytorch import deep_cfr

    out = {"x": [], "expl": [], "time": [], "x_label": "CFR iterations"}
    for n_it in iteration_budgets:
        t0 = time.time()
        solver = deep_cfr.DeepCFRSolver(
            game, policy_network_layers=(64, 64), advantage_network_layers=(64, 64),
            num_iterations=n_it, num_traversals=traversals, learning_rate=1e-3,
            batch_size_advantage=256, batch_size_strategy=256, memory_capacity=int(1e6),
            policy_network_train_steps=1000, advantage_network_train_steps=300,
            reinitialize_advantage_networks=True, seed=seed)
        solver.solve()
        e, _ = exploitability_of(game, solver.action_probabilities)
        out["x"].append(n_it)
        out["expl"].append(e)
        out["time"].append(time.time() - t0)
    return out


# ---------------------------------------------------------------- self-play PPO (ours)
class PolicyValueNet(nn.Module):
    def __init__(self, obs_dim, n_act, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_act)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, mask):
        h = self.body(obs)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


class FixedPolicyNet(nn.Module):
    """Deterministic rule bot with the PolicyValueNet interface, for use as a training opponent.
    pref: actions in order of preference, e.g. (2, 1) = raise if legal, else check/call."""

    def __init__(self, pref, name="bot"):
        super().__init__()
        self.pref, self.name = tuple(pref), name

    def forward(self, obs, mask):
        choice = torch.full((mask.shape[0],), -1, dtype=torch.long)
        for a in reversed(self.pref):
            choice = torch.where(mask[:, a], torch.full_like(choice, a), choice)
        logits = torch.full(mask.shape, -1e9)
        logits[torch.arange(mask.shape[0]), choice.clamp(min=0)] = 0.0
        return logits, torch.zeros(mask.shape[0])


def _probs(net, obs, mask):
    with torch.no_grad():
        logits, _ = net(obs, mask)
    return torch.softmax(logits, -1)


def run_ppo_selfplay(game, iterations, eval_every, episodes_per_iter=256, epochs=4,
                     minibatch=512, lr=3e-4, clip=0.2, ent_coef=0.01, hidden=128,
                     pool_prob=0.0, pool_every=10, pool_size=20,
                     magnet_coef=0.0, magnet_every=50, adv_norm=False, evaluator=None,
                     checkpoint=None, seed=0, resume=None, on_eval=None, fixed_opps=(), fixed_prob=0.0):
    """Self-play PPO with Monte Carlo returns (episodes are short, gamma = 1).

    pool_prob   : prob. that an episode is played against a past snapshot instead of the current self
    magnet_coef : weight of KL(pi || pi_magnet); the magnet is refreshed to the current policy
                  every `magnet_every` iterations (an MMD/R-NaD-style regularizer)
    Tracks exploitability of the current policy (last iterate) and of the running average
    of evaluated tabular policies (average iterate).
    resume      : path of a full training-state file, written at every evaluation (evaluator mode);
                  if it exists at start, training continues from it
    on_eval     : callback(out) after every evaluation, e.g. to save partial metrics
    fixed_opps  : list of fixed opponents (e.g. FixedPolicyNet rule bots), never dropped from the pool
    fixed_prob  : prob. that an episode is played against a uniformly chosen fixed opponent
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    obs_dim = game.information_state_tensor_size()
    n_act = game.num_distinct_actions()
    net = PolicyValueNet(obs_dim, n_act, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    magnet = copy.deepcopy(net)
    pool = [copy.deepcopy(net)]

    # All infostates, for fast batched evaluation of the current policy (small games only).
    # For large games pass evaluator(net) -> dict of metrics instead.
    if evaluator is None:
        _setup_tabular_eval = True
    else:
        _setup_tabular_eval = False
    eval_tab = os_policy.TabularPolicy(game) if _setup_tabular_eval else None
    if _setup_tabular_eval:
        eval_obs = torch.tensor(np.array([s.information_state_tensor() for s in eval_tab.states]),
                                dtype=torch.float32)
        eval_mask = torch.tensor(eval_tab.legal_actions_mask, dtype=torch.bool)

    def current_tabular():
        tab = copy.deepcopy(eval_tab)
        tab.action_probability_array = _probs(net, eval_obs, eval_mask).numpy().astype(np.float64)
        return tab

    def rollout(n_ep):
        """Play n_ep games in lockstep, batching all decisions of the same model."""
        states = [game.new_initial_state() for _ in range(n_ep)]
        seats = rng.integers(2, size=n_ep)
        def pick():
            if fixed_opps and rng.random() < fixed_prob:
                return -2 - int(rng.integers(len(fixed_opps)))
            return int(rng.integers(len(pool))) if rng.random() < pool_prob else -1
        opps = [pick() for _ in range(n_ep)]
        trajs = [[] for _ in range(n_ep)]
        active = list(range(n_ep))
        O, M, A, LP, R = [], [], [], [], []
        while active:
            groups = {}
            still = []
            for i in active:
                s = states[i]
                while s.is_chance_node():
                    acts, probs = zip(*s.chance_outcomes())
                    s.apply_action(int(rng.choice(acts, p=probs)))
                if s.is_terminal():
                    ret = s.returns()
                    for o, m, a, lp, p in trajs[i]:
                        O.append(o); M.append(m); A.append(a); LP.append(lp); R.append(ret[p])
                    continue
                still.append(i)
                p = s.current_player()
                key = -1 if (opps[i] == -1 or p == seats[i]) else opps[i]
                groups.setdefault(key, []).append(i)
            active = still
            for key, idxs in groups.items():
                model = net if key == -1 else (fixed_opps[-2 - key] if key <= -2 else pool[key])
                obs = torch.tensor(np.array([states[i].information_state_tensor() for i in idxs]),
                                   dtype=torch.float32)
                mask = torch.tensor(np.array([states[i].legal_actions_mask() for i in idxs]),
                                    dtype=torch.bool)[:, :n_act]
                pr = _probs(model, obs, mask).numpy().astype(np.float64)
                pr /= pr.sum(1, keepdims=True)
                acts = (pr.cumsum(1) > rng.random((len(idxs), 1))).argmax(1)
                for k, i in enumerate(idxs):
                    a = int(acts[k])
                    if key == -1:
                        trajs[i].append((obs[k], mask[k], a, float(np.log(pr[k, a] + 1e-12)),
                                         states[i].current_player()))
                    states[i].apply_action(a)
        return O, M, A, LP, R

    out = {"x": [], "expl": [], "expl_avg": [], "time": [], "x_label": "episodes"}
    avg_tab, n_avg = None, 0
    t0 = time.time()
    start = 1
    if resume and os.path.exists(resume):
        st = torch.load(resume, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); magnet.load_state_dict(st["magnet"])
        pool = []
        for sd in st["pool"]:
            p = copy.deepcopy(net); p.load_state_dict(sd); pool.append(p)
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        out = st["out"]
        start = st["it"] + 1
        t0 = time.time() - (out["time"][-1] if out["time"] else 0.0)
        print(f"resumed from {resume} at iteration {st['it']}", flush=True)

    def save_state(it):
        tmp = resume + ".tmp"
        torch.save(dict(it=it, net=net.state_dict(), opt=opt.state_dict(), magnet=magnet.state_dict(),
                        pool=[p.state_dict() for p in pool], np_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), out=out), tmp)
        os.replace(tmp, resume)

    for it in range(start, iterations + 1):
        O, M, A, LP, R = rollout(episodes_per_iter)
        O, M = torch.stack(O), torch.stack(M)
        A = torch.tensor(A)
        LP = torch.tensor(LP, dtype=torch.float32)
        R = torch.tensor(R, dtype=torch.float32)
        with torch.no_grad():
            mag_logp = torch.log_softmax(magnet(O, M)[0], -1)
        n = len(A)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, minibatch):
                idx = perm[s:s + minibatch]
                logits, v = net(O[idx], M[idx])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(1, A[idx, None]).squeeze(1)
                adv = R[idx] - v.detach()
                if adv_norm:
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                ratio = torch.exp(logp - LP[idx])
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
                probs = logp_all.exp()
                legal = M[idx]
                ent = -(probs * logp_all).masked_fill(~legal, 0).sum(-1).mean()
                kl = (probs * (logp_all - mag_logp[idx])).masked_fill(~legal, 0).sum(-1).mean()
                loss = pg + 0.5 * ((v - R[idx]) ** 2).mean() - ent_coef * ent + magnet_coef * kl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        if pool_prob > 0 and it % pool_every == 0:
            pool.append(copy.deepcopy(net))
            pool = pool[-pool_size:]
        if magnet_coef > 0 and it % magnet_every == 0:
            magnet = copy.deepcopy(net)
        if it % eval_every == 0 and evaluator is not None:
            metrics = evaluator(net)
            out["x"].append(it * episodes_per_iter)
            out["time"].append(time.time() - t0)
            for k, v in metrics.items():
                out.setdefault(k, []).append(v)
            if checkpoint:
                torch.save(net.state_dict(), checkpoint)
            if resume:
                save_state(it)
            if on_eval:
                on_eval(out)
            print(f"  it {it}/{iterations} ({it * episodes_per_iter / 1e6:.2f}M episodes, "
                  f"{out['time'][-1]:.0f}s) " + " ".join(f"{k} {v:.0f}" for k, v in metrics.items()),
                  flush=True)
        elif it % eval_every == 0:
            tab = current_tabular()
            if not np.isfinite(tab.action_probability_array).all():
                out["diverged_at"] = it
                break
            e = tabular_exploitability(game, tab)
            if avg_tab is None:
                avg_tab = copy.deepcopy(tab)
            else:
                avg_tab.action_probability_array = (
                    avg_tab.action_probability_array * n_avg + tab.action_probability_array) / (n_avg + 1)
            n_avg += 1
            out["x"].append(it * episodes_per_iter)
            out["expl"].append(e)
            out["expl_avg"].append(tabular_exploitability(game, avg_tab))
            out["time"].append(time.time() - t0)
    out["net"] = net
    return out
