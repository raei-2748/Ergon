"""Figures and worked-example numbers for the IJHSR version of the paper.

Reads only the canonical pipeline output (results/boundary_results.csv) and
the cleaned price file used by the pipeline. It does not rerun the analysis.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT))
from pipeline.config import ResearchConfig  # noqa: E402
from pipeline.data import audit_prices  # noqa: E402

results = pd.read_csv(ROOT / "results" / "boundary_results.csv")

grid = results[
    (results.analysis == "pooled_grid")
    & (results.premium_incidence == "premium_passed_through")
    & (results.strike_aud_per_mwh == 300)
    & (results.resolution == "monthly")
    & (results.sampling_filter == "complete_regime_months")
    & (results.alpha_revenue_share.round(5) == 0.14355)
    & (results.beta == 0.08)
    & (results.eta == 1)
    & (results.block_design.str.startswith("3"))
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=False)
panels = [
    ("evening_peak", "A. Evening peak (16:00 to 20:59)"),
    ("midday_trough", "B. Midday window (10:00 to 14:59)"),
]
for ax, (regime, title) in zip(axes, panels):
    d = grid[grid.regime == regime].sort_values("swap_quote_aud_per_mwh")
    x = d.swap_quote_aud_per_mwh
    y = d.break_even_cap_premium_aud_per_mwh
    lo, hi = d.ci95_low_aud_per_mwh, d.ci95_high_aud_per_mwh
    ymin, ymax = lo.min() - 15, hi.max() + 15
    ax.fill_between(x, y, ymax, color="#f2d7d5", alpha=0.6, lw=0)
    ax.fill_between(x, ymin, y, color="#d6eaf8", alpha=0.6, lw=0)
    ax.fill_between(x, lo, hi, color="grey", alpha=0.35, lw=0, label="95% interval")
    ax.plot(x, y, color="black", lw=1.6, label="Break-even premium $q^*$")
    ax.axhline(0, color="black", lw=0.6, ls=":")
    ref = d[d.is_reference_quote]
    ax.plot(ref.swap_quote_aud_per_mwh, ref.break_even_cap_premium_aud_per_mwh, "o", color="black", ms=4)
    ax.text(x.min() + 0.03 * (x.max() - x.min()), ymax - 0.12 * (ymax - ymin), "Swap preferred", color="#922b21")
    ax.text(x.max() - 0.03 * (x.max() - x.min()), ymin + 0.06 * (ymax - ymin), "Cap preferred", color="#1f618d", ha="right")
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(x.min(), x.max())
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Swap quote $F$ (AUD/MWh)")
axes[0].set_ylabel("Cap premium $q$ (AUD/MWh)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "fig3_decision_map.png", dpi=300)


# Figure 1: what the firm pays per MWh under each contract (stylized, using the worked example).
price = np.linspace(-100, 600, 400)
fig, ax = plt.subplots(figsize=(3.4, 2.7))
ax.plot(price, price, color="grey", lw=1.4, ls="--", label="No hedge (pay the market price)")
ax.plot(price, np.full_like(price, 150.0), color="#922b21", lw=1.8, label="Swap at 150")
ax.plot(price, np.minimum(price, 300.0) + 10.0, color="#1f618d", lw=1.8, label="Cap at 300, premium 10")
ax.axvline(0, color="black", lw=0.5, ls=":")
ax.set_xlabel("Market price (AUD/MWh)")
ax.set_ylabel("Price the firm pays (AUD/MWh)")
ax.set_xlim(-100, 600)
ax.set_ylim(-100, 600)
ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig1_payoffs.png", dpi=300)

# Figure 2: price distribution by window, drawn from the pipeline's cleaned prices.
config = ResearchConfig.default(ROOT)
prices = audit_prices(config).prices
fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True)
bins = np.linspace(-200, 800, 81)
for ax, (regime, title), color in zip(axes, panels, ("#cc7040", "#4d86bd")):
    hours = config.regime_hours(regime)
    values = prices.loc[prices["hour"].isin(hours), "rrp"].to_numpy(dtype=float)
    ax.hist(np.clip(values, -200, 800), bins=bins, log=True, color=color, edgecolor="none")
    ax.axvline(0, ls="--", lw=0.9, color="black")
    ax.axvline(300, ls=":", lw=1.2, color="black")
    ax.text(310, 2000, "Strike", fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Price (AUD/MWh)")
axes[0].set_ylabel("Number of half hours (log scale)")
fig.tight_layout()
fig.savefig(OUT / "fig2_bimodal.png", dpi=300)

# Worked example: three stylised months, strike 300, headline exposure loading.
alpha, beta, p0, eta = 0.14355, 0.08, float(grid.reference_price_aud_per_mwh.iloc[0]), 1.0
phi = alpha * (1 - beta) / p0
prices = [-20.0, 80.0, 600.0]
K, F, q = 300.0, 150.0, 10.0
capped = [min(p, K) for p in prices]
mean_c = sum(capped) / 3
var_c = sum((c - mean_c) ** 2 for c in capped) / 3
q_star = F - mean_c - eta * phi / 2 * var_c
print(f"phi={phi:.6f} P0={p0:.2f}")
print("prices", prices, "mean", sum(prices) / 3)
print("cap pays", [c + q for c in capped], "mean", mean_c + q)
print(f"E[C]={mean_c:.2f} Var(C)={var_c:.2f} penalty={eta*phi/2*var_c:.2f} q*={q_star:.2f}")
