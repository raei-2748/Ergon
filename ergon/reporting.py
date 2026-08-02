"""Canonical exports, figures, validation, and reproducibility manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import StudyOutputs, reference_quote
from .config import ResearchConfig
from .model import quote_slope


RESULT_ARTIFACTS = (
    "boundary_results.csv",
    "data_audit_summary.csv",
    "data_month_coverage.csv",
    "data_exclusions.csv",
    "contemporary_data_audit_summary.csv",
    "contemporary_data_month_coverage.csv",
    "contemporary_data_exclusions.csv",
    "contract_quote_application.csv",
    "methodology_config.json",
)
FIGURE_ARTIFACTS = (
    "mini_fig1_bimodal.png",
    "regime_data_completeness.png",
    "year_by_year_reference_boundaries.png",
    "contemporary_validation_boundaries.png",
)
MANIFEST_NAME = "run_manifest.json"


class ValidationError(RuntimeError):
    """Raised when a staged research output violates a declared invariant."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _write_tables(study: StudyOutputs, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    study.boundary_results.to_csv(
        results_dir / "boundary_results.csv",
        index=False,
        float_format="%.15g",
    )
    study.audit.summary.to_csv(results_dir / "data_audit_summary.csv", index=False)
    study.audit.month_coverage.to_csv(results_dir / "data_month_coverage.csv", index=False)
    study.audit.exclusions.to_csv(results_dir / "data_exclusions.csv", index=False)
    if study.contemporary_audit is None:
        pd.DataFrame(
            columns=["scope", "metric", "value", "unit", "definition"]
        ).to_csv(results_dir / "contemporary_data_audit_summary.csv", index=False)
        pd.DataFrame(
            columns=[
                "scope",
                "billing_month",
                "observed_timestamps",
                "expected_timestamps",
                "missing_timestamps",
                "complete_month",
            ]
        ).to_csv(results_dir / "contemporary_data_month_coverage.csv", index=False)
        pd.DataFrame(
            columns=[
                "reason",
                "scope",
                "timestamp",
                "billing_month",
                "source_row",
                "details",
                "action",
            ]
        ).to_csv(results_dir / "contemporary_data_exclusions.csv", index=False)
    else:
        study.contemporary_audit.summary.to_csv(
            results_dir / "contemporary_data_audit_summary.csv", index=False
        )
        study.contemporary_audit.month_coverage.to_csv(
            results_dir / "contemporary_data_month_coverage.csv", index=False
        )
        study.contemporary_audit.exclusions.to_csv(
            results_dir / "contemporary_data_exclusions.csv", index=False
        )
    if study.contract_quote_application.empty:
        pd.DataFrame(
            columns=[
                "quote_date",
                "region",
                "product",
                "delivery_year",
                "delivery_start",
                "delivery_end",
                "observed_swap_quote_aud_per_mwh",
                "traded_volume_mw",
                "source",
                "regime",
                "strike_aud_per_mwh",
                "break_even_cap_premium_aud_per_mwh",
                "ci95_low_aud_per_mwh",
                "ci95_high_aud_per_mwh",
                "observed_cap_premium_aud_per_mwh",
                "instrument_preference",
                "product_match",
            ]
        ).to_csv(results_dir / "contract_quote_application.csv", index=False)
    else:
        study.contract_quote_application.to_csv(
            results_dir / "contract_quote_application.csv",
            index=False,
            float_format="%.15g",
        )
    _write_json(results_dir / "methodology_config.json", study.methodology_config)


def _plot_bimodal_distribution(
    study: StudyOutputs,
    config: ResearchConfig,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    display_min, display_max = -200.0, 800.0
    bins = np.linspace(display_min, display_max, 82)
    colors = ("#cc7040", "#4d86bd")
    panel_labels = ("A", "B")
    for axis, regime, color, panel in zip(
        axes,
        config.main_regimes,
        colors,
        panel_labels,
    ):
        hours = config.regime_hours(regime)
        prices = study.audit.prices.loc[
            study.audit.prices["hour"].isin(hours), "rrp"
        ].to_numpy(dtype=float)
        clipped = np.clip(prices, display_min, display_max)
        axis.hist(clipped, bins=bins, log=True, color=color, edgecolor="none")
        axis.axvline(0.0, linestyle="--", linewidth=1.2, color="black")
        axis.axvline(
            config.headline_strike_aud_per_mwh,
            linestyle=":",
            linewidth=1.4,
            color="green",
        )
        axis.set_title(f"{panel}. {config.regime_label(regime)}")
        axis.set_xlabel("RRP (AUD/MWh, clipped to [-200, 800])")
        axis.set_ylabel("Intervals")
        axis.set_xlim(display_min - 50, display_max + 50)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_completeness(
    study: StudyOutputs,
    config: ResearchConfig,
    path: Path,
) -> None:
    coverage = study.audit.month_coverage.loc[
        study.audit.month_coverage["scope"].isin(config.main_regimes)
    ].copy()
    coverage["month"] = pd.to_datetime(coverage["billing_month"])
    fig, axis = plt.subplots(figsize=(12, 5.5))
    for regime in config.main_regimes:
        rows = coverage.loc[coverage["scope"].eq(regime)].sort_values("month")
        axis.plot(
            rows["month"],
            rows["missing_timestamps"],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=config.regime_label(regime),
        )
    axis.set_title("Regime-specific monthly completeness")
    axis.set_ylabel("Missing period-ending half-hour timestamps")
    axis.set_xlabel("Billing month")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_annual_boundaries(
    study: StudyOutputs,
    config: ResearchConfig,
    path: Path,
) -> None:
    annual = study.boundary_results.loc[
        study.boundary_results["analysis"].eq("annual")
        & study.boundary_results["is_headline_parameters"]
        & study.boundary_results["is_reference_quote"]
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
    for axis, regime in zip(axes, config.main_regimes):
        rows = annual.loc[annual["regime"].eq(regime)].sort_values("year")
        years = rows["year"].astype(int).to_numpy()
        values = rows["break_even_cap_premium_aud_per_mwh"].to_numpy(dtype=float)
        lower = values - rows["ci95_low_aud_per_mwh"].to_numpy(dtype=float)
        upper = rows["ci95_high_aud_per_mwh"].to_numpy(dtype=float) - values
        axis.errorbar(
            years,
            values,
            yerr=np.vstack([lower, upper]),
            fmt="o-",
            capsize=4,
            linewidth=1.5,
        )
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
        axis.set_title(
            f"{config.regime_label(regime)}\n"
            f"F = {reference_quote(study.calibration, regime):.0f} AUD/MWh"
        )
        axis.set_xlabel("Year")
        axis.set_ylabel("Break-even cap premium (AUD/MWh)")
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "Year-by-year reference-quote boundaries\n"
        "95% one-calendar-month bootstrap intervals",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_contemporary_validation(
    study: StudyOutputs,
    config: ResearchConfig,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
    for axis, regime in zip(axes, config.main_regimes):
        rows = study.boundary_results.loc[
            study.boundary_results["regime"].eq(regime)
            & study.boundary_results["analysis"].isin(
                ["pooled_grid", "contemporary_validation"]
            )
            & study.boundary_results["is_headline_parameters"]
            & study.boundary_results["is_reference_quote"]
        ].copy()
        pooled = rows.loc[rows["analysis"].eq("pooled_grid")].head(1)
        later = rows.loc[rows["analysis"].eq("contemporary_validation")].head(1)
        selected = pd.concat([pooled, later], ignore_index=True)
        if len(selected) == 2:
            values = selected["break_even_cap_premium_aud_per_mwh"].to_numpy(
                dtype=float
            )
            lower = values - selected["ci95_low_aud_per_mwh"].to_numpy(dtype=float)
            upper = selected["ci95_high_aud_per_mwh"].to_numpy(dtype=float) - values
            axis.errorbar(
                ["2019-2024", "2025-Jun 2026"],
                values,
                yerr=np.vstack([lower, upper]),
                fmt="o",
                capsize=5,
                markersize=7,
            )
            axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
        else:
            axis.text(
                0.5,
                0.5,
                "Contemporary sample not supplied",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_title(
            f"{config.regime_label(regime)}\n"
            f"F = {reference_quote(study.calibration, regime):.0f} AUD/MWh"
        )
        axis.set_ylabel("Break-even cap premium (AUD/MWh)")
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "Frozen-calibration out-of-sample validation\n"
        "95% three-calendar-month bootstrap intervals",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_figures(study: StudyOutputs, config: ResearchConfig, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_bimodal_distribution(
        study,
        config,
        figures_dir / "mini_fig1_bimodal.png",
    )
    _plot_completeness(
        study,
        config,
        figures_dir / "regime_data_completeness.png",
    )
    _plot_annual_boundaries(
        study,
        config,
        figures_dir / "year_by_year_reference_boundaries.png",
    )
    _plot_contemporary_validation(
        study,
        config,
        figures_dir / "contemporary_validation_boundaries.png",
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _validate_png(path: Path) -> None:
    _require(path.is_file() and path.stat().st_size > 1_000, f"missing or empty figure: {path.name}")
    with path.open("rb") as handle:
        _require(handle.read(8) == b"\x89PNG\r\n\x1a\n", f"invalid PNG signature: {path.name}")


def validate_staged_outputs(
    study: StudyOutputs,
    config: ResearchConfig,
    results_dir: Path,
    figures_dir: Path,
) -> None:
    """Validate schemas and design-level invariants before replacing outputs."""

    _require(
        {path.name for path in results_dir.iterdir() if path.is_file()} == set(RESULT_ARTIFACTS),
        "staged result files do not match the explicit artifact specification",
    )
    _require(
        {path.name for path in figures_dir.iterdir() if path.is_file()} == set(FIGURE_ARTIFACTS),
        "staged figures do not match the explicit artifact specification",
    )

    exported = pd.read_csv(results_dir / "boundary_results.csv")
    required_columns = {
        "analysis",
        "sample",
        "year",
        "regime",
        "resolution",
        "sampling_filter",
        "strike_aud_per_mwh",
        "swap_quote_aud_per_mwh",
        "premium_incidence",
        "alpha_revenue_share",
        "beta",
        "eta",
        "reference_price_aud_per_mwh",
        "break_even_cap_premium_aud_per_mwh",
        "ci95_low_aud_per_mwh",
        "ci95_high_aud_per_mwh",
        "observations",
        "resampling_units",
        "block_design",
        "is_headline_parameters",
        "is_reference_quote",
        "is_holdout",
    }
    _require(required_columns.issubset(exported.columns), "boundary result schema is incomplete")
    _require(len(exported) == len(study.boundary_results), "boundary result row count changed on export")
    numeric = exported[
        [
            "reference_price_aud_per_mwh",
            "break_even_cap_premium_aud_per_mwh",
            "ci95_low_aud_per_mwh",
            "ci95_high_aud_per_mwh",
        ]
    ].to_numpy(dtype=float)
    _require(np.isfinite(numeric).all(), "boundary results contain non-finite numerical values")
    _require(
        exported["reference_price_aud_per_mwh"].nunique() == 1
        and np.isclose(
            exported["reference_price_aud_per_mwh"].iloc[0],
            study.calibration.reference_price_aud_per_mwh,
        ),
        "P0 is not fixed across result rows",
    )

    pooled = exported.loc[exported["analysis"].eq("pooled_grid")]
    group_columns = [
        "regime",
        "strike_aud_per_mwh",
        "alpha_revenue_share",
        "beta",
        "eta",
        "premium_incidence",
    ]
    for keys, rows in pooled.groupby(group_columns, sort=False):
        rows = rows.sort_values("swap_quote_aud_per_mwh")
        quote_changes = np.diff(rows["swap_quote_aud_per_mwh"].to_numpy(dtype=float))
        if len(quote_changes) == 0:
            continue
        regime, strike, alpha, beta, eta, incidence = keys
        del regime, strike, eta
        slope = quote_slope(
            float(alpha),
            float(beta),
            study.calibration.reference_price_aud_per_mwh,
            str(incidence),  # type: ignore[arg-type]
        )
        for column in (
            "break_even_cap_premium_aud_per_mwh",
            "ci95_low_aud_per_mwh",
            "ci95_high_aud_per_mwh",
        ):
            observed_changes = np.diff(rows[column].to_numpy(dtype=float))
            _require(
                np.allclose(observed_changes, slope * quote_changes, atol=1e-10, rtol=1e-10),
                f"quote linearity failed for {column}/{keys}",
            )

    annual = exported.loc[exported["analysis"].eq("annual")]
    expected_design = f"{config.annual_block_months}-calendar-month moving blocks"
    _require(annual["block_design"].eq(expected_design).all(), "annual block design is inconsistent")
    annual_years = annual["year"].astype(int)
    expected_holdout = annual_years.gt(config.calibration_end_year)
    _require(
        annual["is_holdout"].astype(bool).to_numpy().tolist() == expected_holdout.to_numpy().tolist(),
        "holdout flags do not match the pre-specified calibration cutoff",
    )

    for filename in ("data_audit_summary.csv", "data_month_coverage.csv", "data_exclusions.csv"):
        _require((results_dir / filename).stat().st_size > 20, f"audit artifact is empty: {filename}")
    for filename in (
        "contemporary_data_audit_summary.csv",
        "contemporary_data_month_coverage.csv",
        "contemporary_data_exclusions.csv",
        "contract_quote_application.csv",
    ):
        _require(
            (results_dir / filename).stat().st_size > 20,
            f"contemporary artifact is empty: {filename}",
        )
    if study.contemporary_audit is not None:
        contemporary = exported.loc[
            exported["analysis"].eq("contemporary_validation")
        ]
        _require(
            len(contemporary) == len(config.main_regimes),
            "contemporary validation must contain one reference row per main regime",
        )
    if not study.contract_quote_application.empty:
        _require(
            study.contract_quote_application["instrument_preference"]
            .eq("not_identified_without_matched_cap_premium")
            .all(),
            "contract application overstates identification",
        )
    for filename in FIGURE_ARTIFACTS:
        _validate_png(figures_dir / filename)


def _source_files(config: ResearchConfig) -> list[Path]:
    candidates = sorted((config.project_root / "ergon").glob("*.py"))
    candidates.extend(sorted((config.project_root / "tools").glob("*.py")))
    candidates.append(config.project_root / "run_analysis.py")
    return [path for path in candidates if path.is_file()]


def _artifact_records(
    config: ResearchConfig,
    staging_results: Path,
    staging_figures: Path,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for filename in RESULT_ARTIFACTS:
        path = staging_results / filename
        records.append(
            {
                "path": str((config.results_dir / filename).relative_to(config.project_root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    for filename in FIGURE_ARTIFACTS:
        path = staging_figures / filename
        records.append(
            {
                "path": str((config.figures_dir / filename).relative_to(config.project_root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    return sorted(records, key=lambda record: str(record["path"]))


def _write_manifest(
    config: ResearchConfig,
    staging_results: Path,
    staging_figures: Path,
) -> None:
    import matplotlib as mpl

    payload = {
        "schema_version": "2.0",
        "command": "python run_analysis.py",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": mpl.__version__,
        },
        "input_data": [
            {
                "path": str(path.relative_to(config.project_root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in (
                config.price_csv,
                config.contemporary_price_csv,
                config.base_contract_csv,
                config.contemporary_source_manifest,
            )
            if path.is_file()
        ],
        "configuration": {
            "path": str((config.results_dir / "methodology_config.json").relative_to(config.project_root)),
            "sha256": sha256(staging_results / "methodology_config.json"),
        },
        "source_code": [
            {
                "path": str(path.relative_to(config.project_root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in _source_files(config)
        ],
        "environment_specification": [
            {
                "path": str(path.relative_to(config.project_root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in (
                config.project_root / "requirements.txt",
                config.project_root / "environment.yml",
            )
            if path.is_file()
        ],
        "artifacts": _artifact_records(config, staging_results, staging_figures),
    }
    _write_json(staging_results / MANIFEST_NAME, payload)


def _replace_directory(staged: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(staged), str(target))


def publish_study(study: StudyOutputs, config: ResearchConfig) -> int:
    """Build outputs from an empty staging area, validate, then replace them."""

    config.project_root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=".ergon-build-", dir=config.project_root)
    )
    try:
        staging_results = temporary_root / "results"
        staging_figures = temporary_root / "figures"
        _write_tables(study, staging_results)
        _write_figures(study, config, staging_figures)
        validate_staged_outputs(
            study,
            config,
            staging_results,
            staging_figures,
        )
        _write_manifest(config, staging_results, staging_figures)
        _require(
            {path.name for path in staging_results.iterdir() if path.is_file()}
            == {*RESULT_ARTIFACTS, MANIFEST_NAME},
            "manifest creation produced an unexpected result file set",
        )
        _replace_directory(staging_results, config.results_dir)
        _replace_directory(staging_figures, config.figures_dir)
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)
    return verify_manifest(config)


def _verify_records(config: ResearchConfig, records: Iterable[dict[str, object]]) -> None:
    for record in records:
        path = config.project_root / str(record["path"])
        _require(path.is_file(), f"manifest path is missing: {record['path']}")
        _require(sha256(path) == record["sha256"], f"manifest hash mismatch: {record['path']}")
        if "bytes" in record:
            _require(path.stat().st_size == int(record["bytes"]), f"manifest size mismatch: {record['path']}")


def verify_manifest(config: ResearchConfig) -> int:
    """Verify output, input, configuration, and source-code hashes."""

    manifest_path = config.results_dir / MANIFEST_NAME
    _require(manifest_path.is_file(), "run manifest is missing")
    manifest = json.loads(manifest_path.read_text())
    _verify_records(config, manifest["artifacts"])
    input_records = manifest["input_data"]
    if isinstance(input_records, dict):
        input_records = [input_records]
    _verify_records(config, input_records)
    config_record = manifest["configuration"]
    config_path = config.project_root / config_record["path"]
    _require(sha256(config_path) == config_record["sha256"], "configuration hash mismatch")
    _verify_records(config, manifest["source_code"])
    _verify_records(config, manifest.get("environment_specification", []))
    return len(manifest["artifacts"])
