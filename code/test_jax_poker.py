"""Randomized equivalence test: JAX Kuhn/Leduc vs. OpenSpiel (observations, legal actions,
current player, terminal returns). Run: .venv/bin/python test_jax_poker.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pyspiel

from jax_poker import GAMES


def check(game_name, n_games=3000, seed=0):
    G = GAMES[game_name]
    og = pyspiel.load_game(game_name)
    rng = np.random.default_rng(seed)
    step = jax.jit(G.step)
    obs = jax.jit(G.obs)
    mask = jax.jit(G.legal_mask)
    n_dec = 0
    for _ in range(n_games):
        os_state = og.new_initial_state()
        deal = []
        while os_state.is_chance_node():
            a = int(rng.choice([o for o, _ in os_state.chance_outcomes()]))
            deal.append(a)
            os_state.apply_action(a)
        js = G.reset(jax.random.PRNGKey(0))
        if game_name == "leduc_poker":
            remaining = [c for c in range(6) if c not in deal]
            public = int(rng.choice(remaining))
            js["cards"] = jnp.array(deal + [public])
        else:
            js["cards"] = jnp.array(deal)
        while True:
            if os_state.is_chance_node():  # Leduc public card
                os_state.apply_action(int(js["cards"][2]))
                continue
            assert bool(js["done"]) == os_state.is_terminal(), (os_state.history(), js)
            if os_state.is_terminal():
                np.testing.assert_allclose(np.array(js["returns"]), os_state.returns(),
                                           err_msg=str(os_state.history()))
                break
            p = os_state.current_player()
            assert int(G.current_player(js)) == p, os_state.history()
            np.testing.assert_array_equal(np.array(obs(js)), os_state.information_state_tensor(p),
                                          err_msg=str(os_state.history()))
            np.testing.assert_array_equal(np.array(mask(js)).astype(int),
                                          os_state.legal_actions_mask(p), err_msg=str(os_state.history()))
            a = int(rng.choice(os_state.legal_actions()))
            os_state.apply_action(a)
            js = step(js, a)
            n_dec += 1
    print(f"{game_name}: {n_games} random games, {n_dec} decisions: all observations, legal masks, "
          f"players and returns match OpenSpiel")


def check_vn(n=2_000_000):
    """Playing the closed-form equilibrium in the JAX game should earn P1 the game value."""
    from jax_poker import make_vn
    for bet in [1.0, 2.0, 4.0]:
        G = make_vn(bet)
        a_ = bet / ((bet + 1) * (bet + 4))
        b_ = (bet * bet + 4 * bet + 2) / ((bet + 1) * (bet + 4))
        c_ = bet * (bet + 3) / ((bet + 1) * (bet + 4))

        def play(key):
            s = G.reset(key)
            x, y = s["hands"]
            s = G.step(s, ((x < a_) | (x > b_)).astype(jnp.int32))
            s2 = G.step(s, (y > c_).astype(jnp.int32))
            return jnp.where(s["done"], s["returns"][0], s2["returns"][0])

        v = jax.jit(jax.vmap(play))(jax.random.split(jax.random.PRNGKey(0), n)).mean()
        print(f"vn_poker B={bet:g}: simulated value {float(v):.4f} vs closed form {a_:.4f}")
        assert abs(float(v) - a_) < 5e-3


if __name__ == "__main__":
    check("kuhn_poker", 1000)
    check("leduc_poker", 3000)
    check_vn()
