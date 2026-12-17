"""Figure 3: decision map, break-even cap premium q* against the swap quote F (restyled)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

HERE = Path(__file__).resolve().parent
r = pd.read_csv(HERE.parents[1] / "results" / "boundary_results.csv")
g = r[(r.analysis == "pooled_grid") & (r.premium_incidence == "premium_passed_through")
      & (r.strike_aud_per_mwh == 300) & (r.resolution == "monthly")
      & (r.sampling_filter == "complete_regime_months") & (r.alpha_revenue_share.round(5) == 0.14355)
      & (r.beta == 0.08) & (r.eta == 1) & (r.block_design.str.startswith("3"))]

SWAP, CAP, BAND, INK = "#fbe3d3", "#dcebf7", "#9aa5b1", "#1b1f24"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
panels = [("evening_peak", "A. Evening peak (16:00 to 20:59)"),
          ("midday_trough", "B. Midday window (10:00 to 14:59)")]
for ax, (reg, title) in zip(axes, panels):
    d = g[g.regime == reg].sort_values("swap_quote_aud_per_mwh")
    x, y = d.swap_quote_aud_per_mwh, d.break_even_cap_premium_aud_per_mwh
    lo, hi = d.ci95_low_aud_per_mwh, d.ci95_high_aud_per_mwh
    span = hi.max() - lo.min()
    ymin, ymax = lo.min() - 0.08 * span, hi.max() + 0.08 * span
    ax.fill_between(x, y, ymax, color=SWAP, lw=0, zorder=0)
    ax.fill_between(x, ymin, y, color=CAP, lw=0, zorder=0)
    ax.fill_between(x, lo, hi, color=BAND, alpha=0.35, lw=0, zorder=1)
    ax.plot(x, lo, color="#6b7480", lw=0.6, zorder=1)
    ax.plot(x, hi, color="#6b7480", lw=0.6, zorder=1)
    ax.axhline(0, color="#666666", lw=0.7, ls=(0, (3, 3)), zorder=2)
    ax.plot(x, y, color=INK, lw=1.8, zorder=3)
    ref = d[d.is_reference_quote].iloc[0]
    fx, fy = ref.swap_quote_aud_per_mwh, ref.break_even_cap_premium_aud_per_mwh
    ax.plot(fx, fy, "o", ms=5.5, mfc="white", mec=INK, mew=1.4, zorder=4)
    ax.annotate(f"$F$ = {fx:.0f}, $q^*$ = {fy:.1f}".replace("-", "\u2212"), (fx, fy), xytext=(14, -22),
                textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999", lw=0.5), zorder=5)
    xr = x.max() - x.min()
    ax.text(x.min() + 0.04 * xr, ymax - 0.07 * (ymax - ymin), "Swap preferred",
            color="#a04a1a", fontweight="bold", va="top")
    ax.text(x.max() - 0.04 * xr, ymin + 0.06 * (ymax - ymin), "Cap preferred",
            color="#1f5f8f", fontweight="bold", ha="right")
    ax.set(xlim=(x.min(), x.max()), ylim=(ymin, ymax))
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left")
    ax.set_xlabel("Swap quote $F$ (AUD/MWh)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)
axes[0].set_ylabel("Cap premium $q$ (AUD/MWh)")
handles = [Line2D([], [], color=INK, lw=1.8, label="Break-even premium $q^*$"),
           Patch(fc=BAND, alpha=0.35, ec="#6b7480", lw=0.6, label="95% interval"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, label="Illustrative swap quote")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
fig.savefig(HERE / "figures" / "fig3_decision_map.png", dpi=300)
