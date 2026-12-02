"""Numerical check of the magnet-threshold theory on matching pennies with payoff scale R.
(a) Entropic MMD / proximal update (closed form): converges iff alpha > alpha*(eta, R) = (sqrt(1 + eta^2 R^2) - 1) / eta.
(b) Adam on the regularized objectives: scale invariance predicts a boundary alpha* proportional to R (a ray).
-> figs_threshold_toy.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T, ETA = 4000, 0.1
Rs = np.linspace(0.25, 4, 40)
As = np.linspace(0, 2.0, 41)
As_adam = np.linspace(0, 6.0, 49)


def sig(z):
    return 1 / (1 + np.exp(-z))


def mmd_converges(R, a, eta=ETA):
    u, v = 0.5, -0.3                         # logits log(x_H/x_T), log(y_H/y_T); Nash is (0, 0)
    for _ in range(T):
        du = 2 * R * (2 * sig(v) - 1)        # P1's payoff advantage of Heads; P2 gets the negative
        dv = -2 * R * (2 * sig(u) - 1)
        u, v = (u + eta * du) / (1 + eta * a), (v + eta * dv) / (1 + eta * a)   # uniform magnet
        if abs(u) > 50:
            return False
    return np.hypot(u, v) < 1e-3


def adam_converges(R, a, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    th = np.array([0.5, -0.3]); m = np.zeros(2); s = np.zeros(2)
    for t in range(1, T + 1):
        u, v = th
        x, y = sig(u), sig(v)
        # gradients of each player's own regularized objective J_i = payoff_i - a * KL(pi_i || uniform)
        gu = x * (1 - x) * (2 * R * (2 * y - 1) - a * u)
        gv = y * (1 - y) * (-2 * R * (2 * x - 1) - a * v)
        g = np.array([gu, gv])
        m = b1 * m + (1 - b1) * g; s = b2 * s + (1 - b2) * g * g
        th = th + lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)   # ascent for both
        if np.abs(th).max() > 50:
            return False
    return np.hypot(*th) < 2e-2


fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, fn, grid, title in [(axes[0], mmd_converges, As, "(a) entropic MMD step, $\\eta=0.1$"),
                            (axes[1], adam_converges, As_adam, "(b) Adam, lr $=0.05$")]:
    Z = np.array([[fn(R, a) for R in Rs] for a in grid])
    ax.contourf(Rs, grid, Z, levels=[-0.5, 0.5, 1.5], colors=["#f3d6d6", "#d6ecf3"])
    ax.set(xlabel="payoff scale $R$", ylabel="magnet strength $\\alpha$", title=title)
axes[0].plot(Rs, (np.sqrt(1 + ETA ** 2 * Rs ** 2) - 1) / ETA, color="#222222", lw=2,
             label="theory: $\\alpha^*=(\\sqrt{1+\\eta^2R^2}-1)/\\eta\\approx\\eta R^2/2$")
axes[0].legend(fontsize=8, loc="upper left", frameon=False)
# fit a ray through the Adam boundary: smallest converging alpha at each R
Zb = np.array([[adam_converges(R, a) for R in Rs] for a in As_adam])
bound = np.array([As_adam[np.argmax(Zb[:, j])] if Zb[:, j].any() else np.nan for j in range(len(Rs))])
k = np.nanmedian(bound / Rs)
axes[1].plot(Rs, k * Rs, color="#222222", lw=2, ls="--", label=f"ray $\\alpha^*={k:.2f}\\,R$ (fit)")
axes[1].legend(fontsize=8, loc="upper left", frameon=False)
for ax in axes:
    ax.text(0.97, 0.05, "red: diverges / cycles   blue: converges", transform=ax.transAxes, ha="right",
            fontsize=7, color="#555555")
plt.tight_layout()
plt.savefig("../figures/figs_threshold_toy.png", dpi=150)
print(f"saved figs_threshold_toy.png; Adam boundary ratio alpha*/R: median {k:.3f}, "
      f"range {np.nanmin(bound / Rs):.3f}-{np.nanmax(bound / Rs):.3f}")
