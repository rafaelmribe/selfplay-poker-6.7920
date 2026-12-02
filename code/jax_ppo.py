"""Self-play PPO for Kuhn / Leduc entirely in JAX: rollouts, updates, opponent pool and magnet all
run on the accelerator, and many runs (seeds x hyperparameters) are trained in parallel with vmap.

Exploitability is computed exactly with OpenSpiel (C++) between training chunks: the network is
evaluated on every OpenSpiel infostate, which is possible because jax_poker reproduces OpenSpiel's
information_state_tensor bit for bit.

Example (one grid, 3 seeds, 2^14 games per update):
  .venv/bin/python jax_ppo.py --game leduc_poker --num_envs 16384 --updates 400 \
     --grid '{"lr":[3e-4,1e-3],"magnet_coef":[0,0.2]}' --seeds 3 --name leduc_big
"""
import argparse
import itertools
import json
import os
import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_poker import get_game

# Hyperparameters that may differ across parallel runs (vmapped). Everything else is static.
DYN_DEFAULTS = dict(lr=3e-4, ent_coef=0.0, magnet_coef=0.0, magnet_every=50, pool_prob=0.0,
                    pool_every=10, clip=0.2, adv_norm=0.0, vf_coef=0.5,
                    reward_scale=1.0,   # multiplies the returns the learner sees (exploitability stays unscaled)
                    lr_decay=0.0)       # 1 = learning rate decays linearly from lr to 0 over the run's updates


# ----------------------------------------------------------------------------- network
def init_mlp(key, sizes):
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        params.append(dict(w=jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), b=jnp.zeros(n)))
    return params


def init_net(key, obs_dim, n_act, hidden):
    k1, k2, k3 = jax.random.split(key, 3)
    body = init_mlp(k1, [obs_dim, hidden, hidden])
    pi = dict(w=jax.random.normal(k2, (hidden, n_act)) * 0.01, b=jnp.zeros(n_act))
    v = dict(w=jax.random.normal(k3, (hidden, 1)) * 1.0 / jnp.sqrt(hidden), b=jnp.zeros(1))
    return dict(body=body, pi=pi, v=v)


def apply_net(params, obs, mask):
    h = obs
    for layer in params["body"]:
        h = jax.nn.relu(h @ layer["w"] + layer["b"])
    logits = h @ params["pi"]["w"] + params["pi"]["b"]
    logits = jnp.where(mask, logits, -1e9)
    v = (h @ params["v"]["w"] + params["v"]["b"])[..., 0]
    return logits, v


def tree_where(c, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)


# ----------------------------------------------------------------------------- training
def make_trainer(G, num_envs, epochs, num_minibatches, hidden, pool_size, total_updates=1):
    L, A = G.max_len, G.num_actions
    reset = jax.vmap(G.reset)
    step = jax.vmap(G.step)
    obs_fn = jax.vmap(G.obs)
    mask_fn = jax.vmap(G.legal_mask)
    player_fn = jax.vmap(G.current_player)

    def make_opt(lr):
        return optax.chain(optax.clip_by_global_norm(1.0),
                           optax.inject_hyperparams(optax.adam)(learning_rate=lr))

    def init_run(key, hp):
        k1, k2 = jax.random.split(key)
        params = init_net(k1, G.obs_dim, A, hidden)
        opt_state = make_opt(hp["lr"]).init(params)
        pool = jax.tree_util.tree_map(lambda x: jnp.stack([x] * pool_size), params)
        return dict(params=params, opt_state=opt_state, magnet=params, pool=pool,
                    pool_count=jnp.int32(1), pool_ptr=jnp.int32(1 % pool_size),
                    it=jnp.int32(0), key=k2)

    def rollout(params, pool, pool_count, hp, key):
        k_reset, k_seat, k_use, k_idx, k_act = jax.random.split(key, 5)
        states = reset(jax.random.split(k_reset, num_envs))
        seats = jax.random.randint(k_seat, (num_envs,), 0, 2)
        use_pool = jax.random.bernoulli(k_use, hp["pool_prob"], (num_envs,))
        opp_idx = jax.random.randint(k_idx, (num_envs,), 0, jnp.maximum(pool_count, 1))

        def body(states, k):
            obs, mask, p = obs_fn(states), mask_fn(states), player_fn(states)
            logits_cur, _ = apply_net(params, obs, mask)
            logits_pool, _ = jax.vmap(apply_net, in_axes=(0, None, None))(pool, obs, mask)  # (K,B,A)
            logits_opp = logits_pool[opp_idx, jnp.arange(num_envs)]
            is_opp = use_pool & (p != seats)
            logits = jnp.where(is_opp[:, None], logits_opp, logits_cur)
            a = jax.random.categorical(k, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), a]
            active = ~states["done"]
            new = step(states, a)
            states = tree_where(active.reshape((-1,) + (1,) * 0), new, states) if False else \
                jax.tree_util.tree_map(
                    lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o), new, states)
            rec = dict(obs=obs, mask=mask, a=a, logp=logp, p=p, w=(active & ~is_opp).astype(jnp.float32))
            return states, rec

        states, traj = jax.lax.scan(body, states, jax.random.split(k_act, L))  # traj: (L, B, ...)
        ret = states["returns"][jnp.arange(num_envs)[None, :], traj["p"]]        # (L, B)
        flat = jax.tree_util.tree_map(lambda x: x.reshape((L * num_envs,) + x.shape[2:]), traj)
        flat["ret"] = ret.reshape(-1) * hp["reward_scale"]
        return flat

    def loss_fn(params, magnet, batch, hp):
        logits, v = apply_net(params, batch["obs"], batch["mask"])
        logp_all = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(logp_all, batch["a"][:, None], 1)[:, 0]
        w = batch["w"]
        wsum = jnp.maximum(w.sum(), 1.0)
        adv = batch["ret"] - jax.lax.stop_gradient(v)
        mu = (w * adv).sum() / wsum
        sd = jnp.sqrt((w * (adv - mu) ** 2).sum() / wsum) + 1e-8
        adv = jnp.where(hp["adv_norm"] > 0, (adv - mu) / sd, adv)
        ratio = jnp.exp(logp - batch["logp"])
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - hp["clip"], 1 + hp["clip"]) * adv)
        probs = jnp.exp(logp_all)
        legal = batch["mask"]
        ent = -jnp.where(legal, probs * logp_all, 0.0).sum(-1)
        mag_logits, _ = apply_net(magnet, batch["obs"], batch["mask"])
        mag_logp = jax.nn.log_softmax(mag_logits)
        kl = jnp.where(legal, probs * (logp_all - mag_logp), 0.0).sum(-1)
        vf = (v - batch["ret"]) ** 2
        per = pg + hp["vf_coef"] * vf - hp["ent_coef"] * ent + hp["magnet_coef"] * kl
        return (w * per).sum() / wsum

    def update(run, hp):
        key, k_roll, k_perm = jax.random.split(run["key"], 3)
        batch = rollout(run["params"], run["pool"], run["pool_count"], hp, k_roll)
        n = L * num_envs
        mb = n // num_minibatches
        opt = make_opt(hp["lr"])
        # inject_hyperparams keeps the learning rate in the optimizer state, so set it there each update
        frac = jnp.where(hp["lr_decay"] > 0, jnp.maximum(1.0 - run["it"] / total_updates, 0.0), 1.0)
        inj = run["opt_state"][1]
        opt_state0 = (run["opt_state"][0],
                      inj._replace(hyperparams={**inj.hyperparams, "learning_rate": hp["lr"] * frac}))

        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.random.permutation(k, n)[: mb * num_minibatches].reshape(num_minibatches, mb)

            def minibatch(carry, idx):
                params, opt_state = carry
                b = jax.tree_util.tree_map(lambda x: x[idx], batch)
                g = jax.grad(loss_fn)(params, run["magnet"], b, hp)
                upd, opt_state = opt.update(g, opt_state, params)
                return (optax.apply_updates(params, upd), opt_state), None

            return jax.lax.scan(minibatch, (params, opt_state), perm)[0], None

        (params, opt_state), _ = jax.lax.scan(epoch, (run["params"], opt_state0),
                                              jax.random.split(k_perm, epochs))
        it = run["it"] + 1
        add = (hp["pool_prob"] > 0) & (it % hp["pool_every"].astype(jnp.int32) == 0)
        pool = jax.tree_util.tree_map(
            lambda P, x: jnp.where(add, P.at[run["pool_ptr"]].set(x), P), run["pool"], params)
        refresh = (hp["magnet_coef"] > 0) & (it % hp["magnet_every"].astype(jnp.int32) == 0)
        magnet = tree_where(refresh, params, run["magnet"])
        return dict(params=params, opt_state=opt_state, magnet=magnet, pool=pool,
                    pool_count=jnp.where(add, jnp.minimum(run["pool_count"] + 1, pool_size), run["pool_count"]),
                    pool_ptr=jnp.where(add, (run["pool_ptr"] + 1) % pool_size, run["pool_ptr"]),
                    it=it, key=key)

    def train_chunk(run, hp, n_updates):
        def body(run, _):
            return update(run, hp), None
        return jax.lax.scan(body, run, None, length=n_updates)[0]

    return init_run, train_chunk


# ----------------------------------------------------------------------------- evaluation
class VNEvaluator:
    """Von Neumann poker: evaluate the network on a fine grid of hands; exact exploitability on that grid."""

    def __init__(self, G, n=1000):
        from vn_poker import VNPoker
        self.vn = VNPoker(n=n, bet=G.B)
        self.n = n
        h = jnp.array(self.vn.hands, jnp.float32)[:, None]
        p1 = jnp.concatenate([jnp.ones((n, 1)), jnp.zeros((n, 1)), h], 1)
        p2 = jnp.concatenate([jnp.zeros((n, 1)), jnp.ones((n, 1)), h], 1)
        self.obs = jnp.concatenate([p1, p2], 0)
        self.mask = jnp.ones((2 * n, 2), bool)
        self._probs = jax.jit(jax.vmap(lambda p: jax.nn.softmax(apply_net(p, self.obs, self.mask)[0])))

    def probs(self, batched_params):
        return np.asarray(self._probs(batched_params), dtype=np.float64)

    def exploitability(self, probs):
        return self.vn.exploitability(probs[: self.n, 1], probs[self.n:, 1])


class ExactEvaluator:
    """Evaluates many parameter sets on all OpenSpiel infostates; exact exploitability per run."""

    def __init__(self, game_name):
        import pyspiel
        from open_spiel.python import policy as os_policy
        self.pyspiel, self.os_policy = pyspiel, os_policy
        self.game = pyspiel.load_game(game_name)
        self.tab = os_policy.TabularPolicy(self.game)
        self.obs = jnp.array(np.array([s.information_state_tensor() for s in self.tab.states]), jnp.float32)
        self.mask = jnp.array(self.tab.legal_actions_mask, bool)
        self._probs = jax.jit(jax.vmap(lambda p: jax.nn.softmax(apply_net(p, self.obs, self.mask)[0])))

    def probs(self, batched_params):
        return np.asarray(self._probs(batched_params), dtype=np.float64)  # (R, N, A)

    def exploitability(self, probs):
        self.tab.action_probability_array = probs / probs.sum(-1, keepdims=True)
        return self.pyspiel.exploitability(
            self.game, self.os_policy.python_policy_to_pyspiel_policy(self.tab))


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="leduc_poker")
    ap.add_argument("--name", default="jax_run")
    ap.add_argument("--num_envs", type=int, default=4096, help="games per update")
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--evals", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--pool_size", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--grid", default="{}", help="JSON dict of dynamic hyperparameter lists")
    ap.add_argument("--base", default="{}", help="JSON dict of fixed dynamic hyperparameters")
    a = ap.parse_args()

    def save(a, runs, hist, probs, avg_probs):
        os.makedirs("results/jax", exist_ok=True)
        out = dict(args=vars(a), runs=[dict(config=c, seed=s) for c, s in runs], **hist,
                   final_probs=np.asarray(probs).tolist(), avg_probs=np.asarray(avg_probs).tolist())
        tmp = f"results/jax/{a.name}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, f"results/jax/{a.name}.json")

    G = get_game(a.game)
    grid, base = json.loads(a.grid), json.loads(a.base)
    cfgs = [dict(DYN_DEFAULTS, **base, **dict(zip(grid, v))) for v in itertools.product(*grid.values())]
    runs = [(c, s) for c in cfgs for s in range(a.seeds)]
    R = len(runs)
    hp = {k: jnp.array([float(c[k]) for c, _ in runs], jnp.float32) for k in DYN_DEFAULTS}
    keys = jnp.stack([jax.random.PRNGKey(1000 * s + i) for i, (_, s) in enumerate(runs)])
    print(f"{R} parallel runs ({len(cfgs)} configs x {a.seeds} seeds) on {jax.devices()}; "
          f"{a.num_envs} games/update, {a.updates} updates", flush=True)

    init_run, train_chunk = make_trainer(G, a.num_envs, a.epochs, a.minibatches, a.hidden, a.pool_size,
                                         total_updates=a.updates)
    state = jax.jit(jax.vmap(init_run))(keys, hp)
    per_chunk = max(1, a.updates // a.evals)
    chunk = jax.jit(jax.vmap(partial(train_chunk, n_updates=per_chunk)))
    ev = VNEvaluator(G) if a.game.startswith("vn_poker") else ExactEvaluator(a.game)

    hist = dict(x=[], time=[], expl=[[] for _ in range(R)], expl_avg=[[] for _ in range(R)])
    avg_probs, n_avg = None, 0
    t0 = time.time()
    done = 0
    # Full training state is pickled after every eval; rerunning the same command resumes from it.
    ck_path = f"checkpoints/jax/{a.name}.pkl"
    os.makedirs("checkpoints/jax", exist_ok=True)
    if os.path.exists(ck_path):
        ck = pickle.load(open(ck_path, "rb"))
        if ck["args"] == vars(a):
            state = jax.tree_util.tree_map(jnp.asarray, ck["state"])
            hist, avg_probs, n_avg, done = ck["hist"], ck["avg_probs"], ck["n_avg"], ck["done"]
            probs = avg_probs  # placeholder until the next eval
            t0 = time.time() - (hist["time"][-1] if hist["time"] else 0.0)
            print(f"resumed {a.name} at update {done}", flush=True)
        else:
            print(f"ignoring {ck_path}: saved with different arguments", flush=True)
    while done < a.updates:
        state = chunk(state, hp)
        jax.block_until_ready(state["params"])
        done += per_chunk
        probs = ev.probs(state["params"])
        avg_probs = probs if avg_probs is None else (avg_probs * n_avg + probs) / (n_avg + 1)
        n_avg += 1
        for r in range(R):
            hist["expl"][r].append(ev.exploitability(probs[r]))
            hist["expl_avg"][r].append(ev.exploitability(avg_probs[r]))
        hist["x"].append(done * a.num_envs)
        hist["time"].append(time.time() - t0)
        best = np.argsort([h[-1] for h in hist["expl"]])[:3]
        print(f"  {done:5d} updates ({done * a.num_envs / 1e6:.1f}M games/run, "
              f"{done * a.num_envs * R / hist['time'][-1] / 1e6:.2f}M games/s total) "
              f"| median expl {np.median([h[-1] for h in hist['expl']]):.3f} "
              f"| best {[round(hist['expl'][b][-1], 3) for b in best]} | {hist['time'][-1]:.0f}s", flush=True)
        save(a, runs, hist, probs, avg_probs)  # after every eval, so an interrupted run keeps its curves
        with open(ck_path + ".tmp", "wb") as f:
            pickle.dump(dict(args=vars(a), state=jax.tree_util.tree_map(np.asarray, state), hist=hist,
                             avg_probs=avg_probs, n_avg=n_avg, done=done), f)
        os.replace(ck_path + ".tmp", ck_path)

    # summary per config: mean over seeds of the last-5 last-iterate and final average iterate
    print(f"\n{a.name}: last-5 exploitability mean (sd) | avg iterate | config")
    rows = []
    for c in cfgs:
        idx = [i for i, (cc, _) in enumerate(runs) if cc is c]
        last5 = [np.mean(hist["expl"][i][-5:]) for i in idx]
        avg = [hist["expl_avg"][i][-1] for i in idx]
        rows.append((np.mean(last5), np.std(last5), np.mean(avg), {k: c[k] for k in grid}))
    for m, s, av, c in sorted(rows, key=lambda r: r[0]):
        print(f"  {m:.3f} ({s:.3f}) | {av:.3f} | {c}")


if __name__ == "__main__":
    main()
