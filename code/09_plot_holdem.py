"""Hold'em: performance vs. fixed bots over training (results/holdem/*.json) + tournament table."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

files = sorted(glob.glob("results/holdem/ppo*.json"))
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
for f in files:
    r = json.load(open(f))
    x = np.array(r["x"]) / 1e6
    for ax, k in zip(axes, ["vs_random", "vs_call", "vs_raise"]):
        ax.plot(x, r[k], marker="o", ms=3, label=r["variant"])
for ax, k in zip(axes, ["random bot", "calling station", "always-raise bot"]):
    ax.axhline(0, color="k", lw=0.8)
    ax.set(title=f"vs. {k}", xlabel="self-play hands (millions)", ylabel="mbb/hand (duplicate, 2000 deals)")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("../figures/figs_holdem_training.png", dpi=150)
print("saved figs_holdem_training.png")
for f in files:
    r = json.load(open(f))
    print(r["variant"], {k: [round(v) for v in r[k]] for k in ["vs_raise"]})
