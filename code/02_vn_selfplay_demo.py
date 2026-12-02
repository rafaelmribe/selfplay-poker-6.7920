"""Step 2: sanity-check the von Neumann poker solver, then a first self-play demo.

Compares, with exact (full-information) updates on the hand grid:
  - naive self-play (simultaneous multiplicative weights / softmax policy gradient):
      last iterate vs. average iterate
  - MMD (magnetic mirror descent, Sokota et al. 2023) with a uniform magnet: last iterate
Run: .venv/bin/python 02_vn_selfplay_demo.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vn_poker import VNPoker


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # overflow-safe logistic


def selfplay(game, iters=4000, lr=0.5, alpha=0.0):
    """Logit-space mirror descent. alpha=0 -> naive MWU self-play; alpha>0 -> MMD (uniform magnet)."""
    lp = np.zeros(game.n)  # P1 bet logits
    lq = np.zeros(game.n)  # P2 call logits
    p_sum, q_sum = np.zeros(game.n), np.zeros(game.n)
    hist = {"last": [], "avg": []}
    for t in range(1, iters + 1):
        p, q = sigmoid(lp), sigmoid(lq)
        vc, vb = game.p1_action_values(q)
        vf, vk = game.p2_action_values(p)
        # MMD closed form for binary actions with uniform magnet (logit 0):
        lp = (lp + lr * (vb - vc)) / (1 + lr * alpha)
        lq = (lq + lr * (vk - vf)) / (1 + lr * alpha)
        p_sum += p
        q_sum += q
        if t % 20 == 0:
            hist["last"].append(game.exploitability(p, q))
            hist["avg"].append(game.exploitability(p_sum / t, q_sum / t))
    return sigmoid(lp), sigmoid(lq), p_sum / iters, q_sum / iters, hist


if __name__ == "__main__":
    g = VNPoker(n=200, bet=2.0)
    p_star, q_star, info = g.equilibrium()
    print(f"closed form: a={info['a']:.4f} b={info['b']:.4f} c={info['c']:.4f} value={info['value']:.4f}")
    print(f"grid value of closed-form policy = {g.value(p_star, q_star):.4f}, "
          f"exploitability = {g.exploitability(p_star, q_star):.2e}")
    unif = np.full(g.n, 0.5)
    print(f"uniform-random policy exploitability = {g.exploitability(unif, unif):.4f}")

    runs = {
        "naive self-play": selfplay(g, alpha=0.0),
        "MMD (alpha=0.02)": selfplay(g, alpha=0.02),
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    t = np.arange(1, len(runs["naive self-play"][4]["last"]) + 1) * 20
    for name, (p, q, pa, qa, h) in runs.items():
        print(f"{name}: last-iterate expl={h['last'][-1]:.4f}, average-iterate expl={h['avg'][-1]:.4f}")
        axes[0].loglog(t, h["last"], label=f"{name}, last iterate")
        if name.startswith("naive"):
            axes[0].loglog(t, h["avg"], "--", label=f"{name}, average")
    axes[0].set(xlabel="iteration", ylabel="exploitability", title="Convergence")
    axes[0].legend(fontsize=7)

    p_n, q_n = runs["naive self-play"][0], runs["naive self-play"][1]
    p_m, q_m = runs["MMD (alpha=0.02)"][0], runs["MMD (alpha=0.02)"][1]
    axes[1].plot(g.hands, p_star, "k", lw=2, label="equilibrium")
    axes[1].plot(g.hands, p_n, label="naive (last)")
    axes[1].plot(g.hands, p_m, label="MMD (last)")
    axes[1].set(xlabel="P1 hand x", ylabel="P(bet)", title="P1: bluff low, value-bet high")
    axes[1].legend(fontsize=7)
    axes[2].plot(g.hands, q_star, "k", lw=2, label="equilibrium")
    axes[2].plot(g.hands, q_n, label="naive (last)")
    axes[2].plot(g.hands, q_m, label="MMD (last)")
    axes[2].set(xlabel="P2 hand y", ylabel="P(call)", title="P2: call above c = 5/9")
    axes[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("../figures/figs_vn_selfplay.png", dpi=150)
    print("saved figs_vn_selfplay.png")
