"""Figure 1: price the firm pays per MWh under no hedge, a swap at 150, and a cap at 300 with a 10 premium."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GREY, SWAP, CAP = "#1b1f24", "#7a828c", "#b5541c", "#1f5f8f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})
p = np.linspace(-100, 600, 701)
fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.axhline(0, color="#cccccc", lw=0.7, zorder=0)
ax.axvline(300, color="#999999", lw=0.7, ls=(0, (3, 3)), zorder=0)
ax.plot(p, p, color=GREY, lw=1.4, ls=(0, (5, 3)), zorder=2)
ax.plot(p, np.full_like(p, 150.0), color=SWAP, lw=2.0, zorder=3)
ax.plot(p, np.minimum(p, 300) + 10, color=CAP, lw=2.2, zorder=4)
ax.plot(300, 310, "o", ms=5, color=CAP, zorder=5)
ax.text(420, 500, "No hedge", color=GREY, fontweight="bold", ha="right")
ax.text(595, 284, "Cap: strike 300 + premium 10", color=CAP, fontweight="bold", ha="right", va="top")
ax.text(590, 135, "Swap at 150", color=SWAP, fontweight="bold", ha="right", va="top")
ax.text(305, -90, "Strike", color="#666666", fontsize=8, va="bottom")
ax.set(xlim=(-100, 600), ylim=(-100, 600))
ax.set_xticks(range(-100, 601, 100)); ax.set_yticks(range(-100, 601, 100))
ax.set_xlabel("Market price (AUD/MWh)")
ax.set_ylabel("Price the firm pays (AUD/MWh)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=3)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig1_payoffs.png", dpi=300)
