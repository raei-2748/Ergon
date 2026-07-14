# Assymetric Hedging under Bimodal Prices

This codebase is a compact, deterministic research pipeline for estimating the break-even cap premium faced by a financially constrained electricity buyer relative to an ex-ante fixed swap quote. Prices, swap quotes, and cap premiums are measured in AUD/MWh. The analysis command never writes to `paper/`.

Note for Plinio: As you may notice, Claude is one of the contributor for this codebase, which I used to push the github code - but the author is accountable for all the code and experiments. The name "Ergon" is a shorthand nickname for this research project.

## How to Run This

Create the pinned environment, then run the study from the repository root:

```bash
conda env create -f environment.yml
conda activate ergon-mini
python run_analysis.py
```

The command runs the test suite once, performs one analysis execution, builds every declared table and figure from an empty staging directory, verifies the reproducibility manifest, and confirms that the manuscript files did not change. `python run_analysis.py --skip-tests` runs only the analytical pipeline.

## Architecture

The repository follows the order of the research argument.

- `pipeline/data.py` loads the price file, resolves duplicates, checks the half-hour grid, and assesses completeness separately by regime.
- `pipeline/model.py` contains the cap payoff, exposure mapping, break-even identity, calendar-aware resampling, and sufficient-moment calculations.
- `pipeline/analysis.py` fixes the calibration, computes each statistical design once, and transforms shared bootstrap moments across quote and economic-parameter scenarios.
- `pipeline/reporting.py` writes the canonical outputs, generates all figures, validates schemas and identities, and records hashes.
- `run_analysis.py` is the single orchestration command.

The notebook at `notebooks/results.ipynb` is a reporting layer. It reads the generated CSV and JSON files and does not rerun the analysis.

## Methodology

The cap settles on each half-hourly observation as `min(price, strike)` before monthly billing aggregation. Exact duplicate prices collapse to one observation. Every row at a conflicting duplicate timestamp is excluded because the source has no revision sequence that identifies an authoritative record. Timestamps outside the sample or away from the expected period-ending half-hour grid are also excluded.

Completeness is assessed separately for each clock-window regime. Primary monthly inference retains only months containing every expected timestamp for that regime. The reference price `P0` is fixed once as the mean cleaned all-hours price in complete months through 2023, including negative prices. It is not recalibrated by regime, year, holdout sample, or bootstrap draw.

Pooled inference uses moving blocks of genuinely consecutive calendar months. Annual inference uses one-calendar-month resampling because annual samples contain only 8 to 12 complete observations. The interval-resolution sensitivity uses consecutive complete regime days.

The central computational object is the resampled mean and variance of the capped price. Each price design is bootstrapped once. Changes in the swap quote, exposure, pass-through, risk aversion, or premium incidence are then calculated from the same moments. This makes comparisons exact conditional on the resampled price history and removes unnecessary Monte Carlo noise.

For the interval sensitivity, the implementation resamples daily counts, sums, and sums of squares. It does not construct expanded bootstrap matrices of half-hour prices.

## Outputs

`results/boundary_results.csv` is the single canonical result table. It contains the pooled pricing grid, annual estimates, holdout flags, and non-redundant robustness designs. The former headline, reference, annual, and holdout tables are filters of this file.

The data audit is deliberately separated:

- `results/data_audit_summary.csv` contains compact dataset and regime metrics.
- `results/data_month_coverage.csv` contains month-level completeness.
- `results/data_exclusions.csv` records conflicting duplicates, missing timestamps, and other exclusions.

`results/methodology_config.json` records every calibrated input, quote scenario, unit, and resampling rule. `results/run_manifest.json` records hashes for the input data, configuration, source code, pinned environment files, tables, and figures.

The pipeline explicitly generates these figures:

- `notebooks/outputs/figures/mini_fig1_bimodal.png`
- `notebooks/outputs/figures/regime_data_completeness.png`
- `notebooks/outputs/figures/year_by_year_reference_boundaries.png`

Unexpected files are not included merely because they already exist. The output directories are replaced only after the staged build passes validation.

## Tests

The tests cover the analytical identity, premium-incidence slopes, cap-before-aggregation ordering, calendar adjacency, sufficient-statistic equivalence, duplicate handling, grid alignment, regime-specific completeness, fixed calibration, exact quote linearity under common resampling, manuscript-linked headline values, and a deterministic end-to-end build in a temporary project.

## Empirical limits
The quote ranges are scenarios anchored to the pre-2024 spot distribution rather than a matched archive of executable contract quotes. Pass-through and risk aversion remain calibrated inputs. Conflicting duplicate timestamps cannot be resolved authoritatively without source revision metadata. Annual intervals are necessarily imprecise because their samples are small, and one-month resampling does not preserve serial dependence.
