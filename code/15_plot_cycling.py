"""Intuition figure: self-play learning dynamics in matching pennies (unique Nash: both play 50/50).
Multiplicative weights (= softmax policy gradient, mirror descent with entropy) for both players:
the last iterate spirals AWAY from the equilibrium, the running average converges to it, and adding a
magnet (MMD: KL pull toward the uniform policy) makes the last iterate itself converge. -> figs_cycling.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = np.array([[1, -1], [-1, 1]])  # row player's payoff; column player gets -A
ETA, T = 0.1, 600


def run(alpha):
    x, y = np.array([0.8, 0.2]), np.array([0.35, 0.65])
    rho = np.array([0.5, 0.5])
    xs, ys = [], []
    for _ in range(T):
        xs.append(x[0]); ys.append(y[0])
        qx, qy = A @ y, -A.T @ x
        # MMD step with negative-entropy mirror map (alpha = 0 is plain multiplicative weights)
        x = (x * rho ** (ETA * alpha) * np.exp(ETA * qx)) ** (1 / (1 + ETA * alpha)); x /= x.sum()
        y = (y * rho ** (ETA * alpha) * np.exp(ETA * qy)) ** (1 / (1 + ETA * alpha)); y /= y.sum()
    return np.array(xs), np.array(ys)


plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
xs, ys = run(0.0)
avg_x, avg_y = np.cumsum(xs) / np.arange(1, T + 1), np.cumsum(ys) / np.arange(1, T + 1)
mx, my = run(1.0)
panels = [(xs, ys, "#257de0", "Naive self-play: last iterate\nspirals away from equilibrium"),
          (avg_x, avg_y, "#f47230", "Same run, average of iterates:\nconverges to equilibrium"),
          (mx, my, "#00b894", "Self-play + magnet (MMD):\nlast iterate converges")]
for ax, (px, py, col, title) in zip(axes, panels):
    ax.plot(px, py, color=col, lw=1.5)
    ax.scatter(px[0], py[0], color="#444444", s=25, zorder=3)
    ax.annotate("start", (px[0], py[0]), xytext=(6, 4), textcoords="offset points", fontsize=8, color="#444444")
    ax.scatter(0.5, 0.5, marker="*", s=180, color="#222222", zorder=4)
    ax.annotate("Nash (50/50)", (0.5, 0.5), xytext=(8, -12), textcoords="offset points", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), title=title, xlabel="P(player 1 plays Heads)")
    ax.set_aspect("equal")
    ax.grid(color="#eeeeee", lw=0.6)
axes[0].set_ylabel("P(player 2 plays Heads)")
fig.suptitle("Matching pennies: why self-play cycles, and two ways to stop it", fontsize=11, color="#333333")
plt.tight_layout()
plt.savefig("../figures/figs_cycling.png", dpi=150)
print("saved figs_cycling.png")
