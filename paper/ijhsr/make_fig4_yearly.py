"""Figure 4: year-by-year break-even cap premium with 95% intervals (data from Table 3)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE.parents[1] / "results" / "boundary_results.csv")
a = df[(df.analysis == "annual") & (df.strike_aud_per_mwh == 300) & (df.premium_incidence == "premium_passed_through")]
a = a[((a.regime == "evening_peak") & (a.swap_quote_aud_per_mwh == 100)) |
      ((a.regime == "midday_trough") & (a.swap_quote_aud_per_mwh == 25))]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7, 3.4))
years = sorted(a.year.unique()); x = np.arange(len(years)); w = 0.36
for off, (reg, lab, col) in zip((-w/2, w/2), (("evening_peak", "Evening peak (F = 100)", "#cc7040"),
                                              ("midday_trough", "Midday window (F = 25)", "#4d86bd"))):
    r = a[a.regime == reg].set_index("year").loc[years]
    y = r.break_even_cap_premium_aud_per_mwh.values
    err = [y - r.ci95_low_aud_per_mwh.values, r.ci95_high_aud_per_mwh.values - y]
    ax.bar(x + off, y, w, color=col, label=lab, yerr=err, capsize=3, error_kw={"lw": 0.8})
    print(reg, np.round(y, 1))
ax.axhline(0, color="black", lw=0.8)
ax.axvspan(len(years) - 1.5, len(years) - 0.5, color="grey", alpha=0.12, lw=0)
ax.text(len(years) - 1, ax.get_ylim()[1] * 0.92, "Holdout", ha="center", fontsize=8)
ax.set_xticks(x, [str(int(v)) for v in years])
ax.set_ylabel("Break-even premium $q^*$ (AUD/MWh)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig4_yearly.png", dpi=300)
