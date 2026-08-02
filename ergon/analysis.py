"""Empirical design built around reusable price moments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from .config import ResearchConfig
from .contemporary import ObservedContractQuote
from .data import DataAudit
from .model import (
    BoundaryEstimate,
    PremiumIncidence,
    ResampledMoments,
    calendar_day_block_indices,
    calendar_month_block_indices,
    cap_price,
    estimate_boundary,
    moments_from_group_statistics,
    moments_from_values,
)


Resolution = Literal["monthly", "interval"]


@dataclass(frozen=True)
class Calibration:
    """Fixed normalization price and ex-ante regime quote scenarios."""

    reference_price_aud_per_mwh: float
    quote_scenarios: pd.DataFrame


@dataclass(frozen=True)
class StudyOutputs:
    """All in-memory objects required by the reporting layer."""

    audit: DataAudit
    contemporary_audit: DataAudit | None
    calibration: Calibration
    boundary_results: pd.DataFrame
    contract_quote_application: pd.DataFrame
    methodology_config: dict[str, Any]


@dataclass(frozen=True)
class SensitivitySpec:
    """One non-redundant robustness design."""

    parameter: str
    value: str
    unit: str
    regime: str
    resolution: Resolution = "monthly"
    complete_months_only: bool = True
    block_length: int = 3
    eta: float = 1.0
    note: str = ""
    quote_regime: str | None = None


def _seed_for(config: ResearchConfig, *parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return config.seed + int(digest[:8], 16) % 1_000_000_000


def monthly_price_series(
    audit: DataAudit,
    config: ResearchConfig,
    regime: str,
    strike_aud_per_mwh: float | None,
    complete_months_only: bool,
) -> pd.DataFrame:
    """Apply any cap at interval resolution, then aggregate by billing month."""

    hours = config.regime_hours(regime)
    subset = audit.prices.loc[audit.prices["hour"].isin(hours)].copy()
    if complete_months_only:
        subset = subset.loc[subset["billing_month"].isin(audit.complete_months[regime])]
    if strike_aud_per_mwh is None:
        subset["analysis_price_aud_per_mwh"] = subset["rrp"].to_numpy(dtype=float)
    else:
        subset["analysis_price_aud_per_mwh"] = cap_price(
            subset["rrp"], strike_aud_per_mwh
        )
    monthly = (
        subset.groupby("billing_month", sort=True)
        .agg(
            spot_mean_aud_per_mwh=("rrp", "mean"),
            analysis_mean_aud_per_mwh=("analysis_price_aud_per_mwh", "mean"),
            observed_regime_intervals=("rrp", "size"),
        )
        .reset_index()
    )
    monthly["year"] = monthly["billing_month"].dt.year.astype(int)
    return monthly


def build_calibration(audit: DataAudit, config: ResearchConfig) -> Calibration:
    """Fix P0 and quote scenarios using only information through 2023."""

    calibration_months = audit.complete_months["all_hours"]
    p0_sample = audit.prices.loc[
        audit.prices["year"].le(config.calibration_end_year)
        & audit.prices["billing_month"].isin(calibration_months),
        "rrp",
    ]
    if p0_sample.empty:
        raise ValueError("fixed P0 calibration sample is empty")
    reference_price = float(p0_sample.mean())
    if reference_price <= 0.0:
        raise ValueError("fixed P0 calibration must be positive")

    quote_rows: list[dict[str, object]] = []
    for regime in config.main_regimes:
        monthly = monthly_price_series(
            audit,
            config,
            regime,
            strike_aud_per_mwh=None,
            complete_months_only=True,
        )
        training = monthly.loc[
            monthly["year"].le(config.calibration_end_year),
            "spot_mean_aud_per_mwh",
        ]
        q10, q90 = training.quantile(config.quote_quantiles).to_numpy(dtype=float)
        lower = max(
            0.0,
            math.floor(q10 / config.quote_step_aud_per_mwh)
            * config.quote_step_aud_per_mwh,
        )
        upper = max(
            lower + config.quote_step_aud_per_mwh,
            math.ceil(q90 / config.quote_step_aud_per_mwh)
            * config.quote_step_aud_per_mwh,
        )
        quotes = np.arange(
            lower,
            upper + config.quote_step_aud_per_mwh / 2,
            config.quote_step_aud_per_mwh,
        )
        median_spot = float(training.median())
        reference_quote = float(quotes[np.argmin(np.abs(quotes - median_spot))])
        for quote in quotes:
            quote_rows.append(
                {
                    "regime": regime,
                    "swap_quote_aud_per_mwh": float(quote),
                    "training_spot_q10_aud_per_mwh": float(q10),
                    "training_spot_q90_aud_per_mwh": float(q90),
                    "training_spot_median_aud_per_mwh": median_spot,
                    "reference_quote_aud_per_mwh": reference_quote,
                    "quote_step_aud_per_mwh": config.quote_step_aud_per_mwh,
                    "quote_rule": (
                        f"{config.analysis_years[0]}-{config.calibration_end_year} complete-regime-month "
                        f"q10-q90 rounded outward to {config.quote_step_aud_per_mwh:g} AUD/MWh; "
                        "lower bound floored at zero"
                    ),
                }
            )
    scenarios = pd.DataFrame(quote_rows).sort_values(
        ["regime", "swap_quote_aud_per_mwh"], kind="stable"
    ).reset_index(drop=True)
    return Calibration(reference_price, scenarios)


def reference_quote(calibration: Calibration, regime: str) -> float:
    rows = calibration.quote_scenarios.loc[
        calibration.quote_scenarios["regime"].eq(regime),
        "reference_quote_aud_per_mwh",
    ]
    if rows.empty:
        raise KeyError(f"no quote scenario for regime {regime!r}")
    return float(rows.iloc[0])


class _MomentEngine:
    """Small cache that computes each statistical design once."""

    def __init__(self, audit: DataAudit, config: ResearchConfig) -> None:
        self.audit = audit
        self.config = config
        self._monthly_series: dict[tuple[str, float, bool], pd.DataFrame] = {}
        self._moments: dict[tuple[object, ...], ResampledMoments] = {}

    def _series(
        self,
        regime: str,
        strike_aud_per_mwh: float,
        complete_months_only: bool,
    ) -> pd.DataFrame:
        key = (regime, float(strike_aud_per_mwh), complete_months_only)
        if key not in self._monthly_series:
            self._monthly_series[key] = monthly_price_series(
                self.audit,
                self.config,
                regime,
                strike_aud_per_mwh,
                complete_months_only,
            )
        return self._monthly_series[key]

    def monthly(
        self,
        *,
        regime: str,
        strike_aud_per_mwh: float,
        years: Sequence[int] | None,
        complete_months_only: bool,
        block_months: int,
        seed: int,
    ) -> ResampledMoments:
        years_key = None if years is None else tuple(int(year) for year in years)
        key = (
            "monthly",
            regime,
            float(strike_aud_per_mwh),
            years_key,
            complete_months_only,
            int(block_months),
            int(seed),
        )
        if key in self._moments:
            return self._moments[key]
        monthly = self._series(regime, strike_aud_per_mwh, complete_months_only)
        if years_key is not None:
            monthly = monthly.loc[monthly["year"].isin(years_key)]
        monthly = monthly.sort_values("billing_month").reset_index(drop=True)
        values = monthly["analysis_mean_aud_per_mwh"].to_numpy(dtype=float)
        periods = pd.PeriodIndex(monthly["billing_month"], freq="M")
        if len(values) < 2:
            raise ValueError(f"fewer than two monthly observations for {regime}/{years_key}")
        effective_block = min(int(block_months), len(values))
        indices = calendar_month_block_indices(
            periods,
            effective_block,
            self.config.bootstrap_draws,
            seed,
        )
        moments = moments_from_values(
            values,
            indices,
            f"{effective_block}-calendar-month moving blocks",
        )
        self._moments[key] = moments
        return moments

    def interval(
        self,
        *,
        regime: str,
        strike_aud_per_mwh: float,
        block_days: int,
        seed: int,
    ) -> ResampledMoments:
        key = (
            "interval",
            regime,
            float(strike_aud_per_mwh),
            int(block_days),
            int(seed),
        )
        if key in self._moments:
            return self._moments[key]
        hours = self.config.regime_hours(regime)
        expected_per_day = len(hours) * (60 // self.config.interval_minutes)
        subset = self.audit.prices.loc[self.audit.prices["hour"].isin(hours)].copy()
        subset["capped"] = cap_price(subset["rrp"], strike_aud_per_mwh)
        subset["capped_squared"] = subset["capped"] ** 2
        daily = (
            subset.groupby("date", sort=True)
            .agg(
                count=("capped", "size"),
                total=("capped", "sum"),
                total_squares=("capped_squared", "sum"),
            )
            .loc[lambda frame: frame["count"].eq(expected_per_day)]
        )
        dates = pd.DatetimeIndex(daily.index).sort_values()
        daily = daily.reindex(dates)
        if len(daily) < 2:
            raise ValueError(f"fewer than two complete regime days for {regime}")
        effective_block = min(int(block_days), len(daily))
        indices = calendar_day_block_indices(
            dates,
            effective_block,
            self.config.bootstrap_draws,
            seed,
        )
        moments = moments_from_group_statistics(
            daily["count"].to_numpy(dtype=float),
            daily["total"].to_numpy(dtype=float),
            daily["total_squares"].to_numpy(dtype=float),
            indices,
            f"{effective_block}-calendar-day moving blocks over complete regime days",
        )
        self._moments[key] = moments
        return moments


def _alpha_operating_share(alpha_revenue_share: float, config: ResearchConfig) -> float:
    return alpha_revenue_share / (1.0 - config.operating_margin)


def _quotes(calibration: Calibration, regime: str) -> np.ndarray:
    return calibration.quote_scenarios.loc[
        calibration.quote_scenarios["regime"].eq(regime),
        "swap_quote_aud_per_mwh",
    ].to_numpy(dtype=float)


def _result_row(
    *,
    config: ResearchConfig,
    calibration: Calibration,
    moments: ResampledMoments,
    analysis: str,
    sample: str,
    regime: str,
    resolution: Resolution,
    sampling_filter: str,
    strike_aud_per_mwh: float,
    swap_quote_aud_per_mwh: float,
    incidence: PremiumIncidence,
    alpha_revenue_share: float,
    beta: float,
    eta: float,
    year: int | None = None,
    sensitivity_parameter: str = "",
    sensitivity_value: str = "",
    sensitivity_unit: str = "",
    notes: str = "",
) -> dict[str, object]:
    estimate: BoundaryEstimate = estimate_boundary(
        moments,
        swap_quote_aud_per_mwh,
        alpha_revenue_share,
        beta,
        eta,
        calibration.reference_price_aud_per_mwh,
        incidence,
    )
    ref_regime = "midday_trough" if regime in {"midday_trough_2hr", "solar_peak_flottmann"} else regime
    ref_quote = reference_quote(calibration, ref_regime)
    return {
        "analysis": analysis,
        "sample": sample,
        "year": year,
        "regime": regime,
        "resolution": resolution,
        "sampling_filter": sampling_filter,
        "sensitivity_parameter": sensitivity_parameter,
        "sensitivity_value": sensitivity_value,
        "sensitivity_unit": sensitivity_unit,
        "strike_aud_per_mwh": float(strike_aud_per_mwh),
        "swap_quote_aud_per_mwh": float(swap_quote_aud_per_mwh),
        "premium_incidence": incidence,
        "energy_share_operating_cost": _alpha_operating_share(alpha_revenue_share, config),
        "alpha_revenue_share": float(alpha_revenue_share),
        "operating_margin": config.operating_margin,
        "beta": float(beta),
        "eta": float(eta),
        "reference_price_aud_per_mwh": calibration.reference_price_aud_per_mwh,
        "break_even_cap_premium_aud_per_mwh": estimate.premium_aud_per_mwh,
        "ci95_low_aud_per_mwh": estimate.ci95_low_aud_per_mwh,
        "ci95_high_aud_per_mwh": estimate.ci95_high_aud_per_mwh,
        "observations": moments.n_observations,
        "resampling_units": moments.n_resampling_units,
        "block_design": moments.block_design,
        "is_headline_parameters": bool(
            np.isclose(alpha_revenue_share, config.headline_alpha_revenue_share)
            and np.isclose(beta, config.headline_beta)
            and np.isclose(eta, config.headline_eta)
            and incidence == config.primary_premium_incidence
            and np.isclose(strike_aud_per_mwh, config.headline_strike_aud_per_mwh)
        ),
        "is_reference_quote": bool(np.isclose(swap_quote_aud_per_mwh, ref_quote)),
        "is_holdout": bool(year is not None and year > config.calibration_end_year),
        "notes": notes,
    }


def _build_pooled_grid(
    engine: _MomentEngine,
    calibration: Calibration,
    config: ResearchConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sample = f"{config.analysis_years[0]}-{config.analysis_years[-1]}"
    for regime in config.main_regimes:
        quotes = _quotes(calibration, regime)
        for strike in config.strikes_aud_per_mwh:
            seed = _seed_for(
                config,
                "grid",
                regime,
                strike,
                config.headline_alpha_revenue_share,
                config.headline_beta,
                config.primary_premium_incidence,
            )
            moments = engine.monthly(
                regime=regime,
                strike_aud_per_mwh=strike,
                years=None,
                complete_months_only=True,
                block_months=config.pooled_block_months,
                seed=seed,
            )
            for alpha in config.alpha_revenue_shares:
                for beta in config.betas:
                    for incidence in config.premium_incidences:
                        for quote in quotes:
                            rows.append(
                                _result_row(
                                    config=config,
                                    calibration=calibration,
                                    moments=moments,
                                    analysis="pooled_grid",
                                    sample=sample,
                                    regime=regime,
                                    resolution="monthly",
                                    sampling_filter="complete_regime_months",
                                    strike_aud_per_mwh=strike,
                                    swap_quote_aud_per_mwh=float(quote),
                                    incidence=incidence,  # type: ignore[arg-type]
                                    alpha_revenue_share=alpha,
                                    beta=beta,
                                    eta=config.headline_eta,
                                )
                            )
    return rows


def _build_annual_results(
    engine: _MomentEngine,
    calibration: Calibration,
    config: ResearchConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for regime in config.main_regimes:
        quotes = _quotes(calibration, regime)
        ref_quote = reference_quote(calibration, regime)
        for year in config.analysis_years:
            seed = _seed_for(
                config,
                "annual",
                year,
                regime,
                ref_quote,
                config.primary_premium_incidence,
            )
            moments = engine.monthly(
                regime=regime,
                strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                years=(year,),
                complete_months_only=True,
                block_months=config.annual_block_months,
                seed=seed,
            )
            for incidence in config.premium_incidences:
                for quote in quotes:
                    rows.append(
                        _result_row(
                            config=config,
                            calibration=calibration,
                            moments=moments,
                            analysis="annual",
                            sample=f"year_{year}",
                            year=year,
                            regime=regime,
                            resolution="monthly",
                            sampling_filter="complete_regime_months",
                            strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                            swap_quote_aud_per_mwh=float(quote),
                            incidence=incidence,  # type: ignore[arg-type]
                            alpha_revenue_share=config.headline_alpha_revenue_share,
                            beta=config.headline_beta,
                            eta=config.headline_eta,
                            notes=(
                                f"P0 and quote scenarios fixed using data through {config.calibration_end_year}"
                            ),
                        )
                    )
    return rows


def sensitivity_specs(config: ResearchConfig) -> tuple[SensitivitySpec, ...]:
    """Declare robustness designs not already represented by the pooled grid."""

    specs: list[SensitivitySpec] = []
    for regime in config.main_regimes:
        specs.append(
            SensitivitySpec(
                "complete_month_rule",
                "all_observed_months",
                "sampling filter",
                regime,
                complete_months_only=False,
                block_length=config.pooled_block_months,
                note="includes incomplete regime months",
            )
        )
        specs.append(
            SensitivitySpec(
                "resolution",
                "interval",
                "price resolution",
                regime,
                resolution="interval",
                block_length=config.interval_block_days,
                note="cap settled at interval resolution and resampled by complete regime day",
            )
        )
        for block_months in (1, 6, 12):
            specs.append(
                SensitivitySpec(
                    "calendar_month_block_length",
                    str(block_months),
                    "months",
                    regime,
                    block_length=block_months,
                )
            )
        for eta in config.etas:
            if not np.isclose(eta, config.headline_eta):
                specs.append(
                    SensitivitySpec(
                        "risk_aversion",
                        f"{eta:g}",
                        "coefficient",
                        regime,
                        block_length=config.pooled_block_months,
                        eta=eta,
                    )
                )
    specs.extend(
        [
            SensitivitySpec(
                "regime_window",
                "10:00-11:59",
                "clock window",
                "midday_trough_2hr",
                block_length=config.pooled_block_months,
                quote_regime="midday_trough",
            ),
            SensitivitySpec(
                "regime_window",
                "08:00-16:59",
                "clock window",
                "solar_peak_flottmann",
                block_length=config.pooled_block_months,
                quote_regime="midday_trough",
            ),
        ]
    )
    return tuple(specs)


def _build_sensitivity_results(
    engine: _MomentEngine,
    calibration: Calibration,
    config: ResearchConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sample = f"{config.analysis_years[0]}-{config.analysis_years[-1]}"
    for spec in sensitivity_specs(config):
        quote_regime = spec.quote_regime or spec.regime
        quote = reference_quote(calibration, quote_regime)
        if spec.resolution == "interval":
            seed = _seed_for(config, "resolution", spec.regime, "interval")
            moments = engine.interval(
                regime=spec.regime,
                strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                block_days=spec.block_length,
                seed=seed,
            )
            sampling_filter = "complete_regime_days"
        else:
            if spec.parameter == "complete_month_rule":
                seed = _seed_for(config, "complete", spec.regime, False)
            elif spec.parameter == "calendar_month_block_length":
                seed = _seed_for(config, "month-block", spec.regime, spec.block_length)
            elif spec.parameter == "regime_window":
                seed = _seed_for(config, "window", spec.regime)
            else:
                seed = _seed_for(
                    config,
                    "grid",
                    spec.regime,
                    config.headline_strike_aud_per_mwh,
                    config.headline_alpha_revenue_share,
                    config.headline_beta,
                    config.primary_premium_incidence,
                )
            moments = engine.monthly(
                regime=spec.regime,
                strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                years=None,
                complete_months_only=spec.complete_months_only,
                block_months=spec.block_length,
                seed=seed,
            )
            sampling_filter = (
                "complete_regime_months"
                if spec.complete_months_only
                else "all_observed_months"
            )
        rows.append(
            _result_row(
                config=config,
                calibration=calibration,
                moments=moments,
                analysis="sensitivity",
                sample=sample,
                regime=spec.regime,
                resolution=spec.resolution,
                sampling_filter=sampling_filter,
                strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                swap_quote_aud_per_mwh=quote,
                incidence=config.primary_premium_incidence,  # type: ignore[arg-type]
                alpha_revenue_share=config.headline_alpha_revenue_share,
                beta=config.headline_beta,
                eta=spec.eta,
                sensitivity_parameter=spec.parameter,
                sensitivity_value=spec.value,
                sensitivity_unit=spec.unit,
                notes=spec.note,
            )
        )
    return rows


def _build_contemporary_validation(
    audit: DataAudit,
    calibration: Calibration,
    config: ResearchConfig,
    contemporary_config: ResearchConfig,
) -> list[dict[str, object]]:
    """Evaluate the frozen headline design on the later price sample."""

    engine = _MomentEngine(audit, contemporary_config)
    rows: list[dict[str, object]] = []
    sample_end_month = (
        pd.Timestamp(contemporary_config.sample_end) - pd.Timedelta(nanoseconds=1)
    ).strftime("%Y-%m")
    sample = f"{contemporary_config.sample_start[:7]}_to_{sample_end_month}"
    for regime in config.main_regimes:
        quote = reference_quote(calibration, regime)
        moments = engine.monthly(
            regime=regime,
            strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
            years=None,
            complete_months_only=True,
            block_months=config.pooled_block_months,
            seed=_seed_for(config, "contemporary", regime, quote),
        )
        rows.append(
            _result_row(
                config=config,
                calibration=calibration,
                moments=moments,
                analysis="contemporary_validation",
                sample=sample,
                regime=regime,
                resolution="monthly",
                sampling_filter="complete_regime_months",
                strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
                swap_quote_aud_per_mwh=quote,
                incidence=config.primary_premium_incidence,  # type: ignore[arg-type]
                alpha_revenue_share=config.headline_alpha_revenue_share,
                beta=config.headline_beta,
                eta=config.headline_eta,
                notes=(
                    "out-of-sample validation; 2019-2023 P0 and quote calibration frozen; "
                    "2025-2026 source is the arithmetic mean of six final five-minute "
                    "dispatch prices per period-ending half-hour"
                ),
            )
        )
    return rows


def _build_observed_quote_application(
    engine: _MomentEngine,
    calibration: Calibration,
    config: ResearchConfig,
    quote: ObservedContractQuote,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Map an observed base-future price into the boundary without ranking."""

    rows: list[dict[str, object]] = []
    application_rows: list[dict[str, object]] = []
    swap_quote = quote.settlement_price_aud_per_mwh
    for regime in config.main_regimes:
        moments = engine.monthly(
            regime=regime,
            strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
            years=None,
            complete_months_only=True,
            block_months=config.pooled_block_months,
            seed=_seed_for(config, "observed-quote", regime, swap_quote),
        )
        row = _result_row(
            config=config,
            calibration=calibration,
            moments=moments,
            analysis="observed_quote_application",
            sample=f"{config.analysis_years[0]}-{config.analysis_years[-1]}",
            regime=regime,
            resolution="monthly",
            sampling_filter="complete_regime_months",
            strike_aud_per_mwh=config.headline_strike_aud_per_mwh,
            swap_quote_aud_per_mwh=swap_quote,
            incidence=config.primary_premium_incidence,  # type: ignore[arg-type]
            alpha_revenue_share=config.headline_alpha_revenue_share,
            beta=config.headline_beta,
            eta=config.headline_eta,
            notes=(
                "observed Q1 base-future price used as F; product is not matched to "
                "the regime windows; no matched cap premium q is available"
            ),
        )
        rows.append(row)
        application_rows.append(
            {
                "quote_date": quote.quote_date.date().isoformat(),
                "region": quote.region,
                "product": quote.product,
                "delivery_year": quote.delivery_year,
                "delivery_start": quote.delivery_start.date().isoformat(),
                "delivery_end": quote.delivery_end.date().isoformat(),
                "observed_swap_quote_aud_per_mwh": swap_quote,
                "traded_volume_mw": quote.traded_volume_mw,
                "source": quote.source,
                "regime": regime,
                "strike_aud_per_mwh": config.headline_strike_aud_per_mwh,
                "break_even_cap_premium_aud_per_mwh": row[
                    "break_even_cap_premium_aud_per_mwh"
                ],
                "ci95_low_aud_per_mwh": row["ci95_low_aud_per_mwh"],
                "ci95_high_aud_per_mwh": row["ci95_high_aud_per_mwh"],
                "observed_cap_premium_aud_per_mwh": np.nan,
                "instrument_preference": "not_identified_without_matched_cap_premium",
                "product_match": "base_future_not_regime_matched",
            }
        )
    return rows, pd.DataFrame(application_rows)


def build_methodology_config(
    audit: DataAudit,
    calibration: Calibration,
    config: ResearchConfig,
    contemporary_audit: DataAudit | None = None,
    observed_quote: ObservedContractQuote | None = None,
) -> dict[str, Any]:
    """Create the human-readable, machine-verifiable methodology record."""

    payload = {
        "schema_version": "2.0",
        "study": "Distribution-sensitive cap-premium boundary",
        "input_data": {
            "path": config.price_data_relative_path,
            "grain": "one non-intervention SA1 price per period-ending half-hour timestamp",
            "sample_start_exclusive": config.sample_start,
            "sample_end_inclusive": config.sample_end,
        },
        "configuration": config.as_serializable_dict(),
        "model": {
            "cap_settlement": "C_t(K) = min(P_t, K) at half-hour resolution before monthly aggregation",
            "exposure_loading": "phi = alpha * (1 - beta) / P0",
            "boundary": "q* = [phi(F - E[C]) - 0.5 * eta * phi^2 Var(C)] / premium_phi",
            "price_units": "AUD/MWh",
            "variance_units": "AUD^2/MWh^2",
        },
        "calibration": {
            "reference_price_aud_per_mwh": calibration.reference_price_aud_per_mwh,
            "reference_price_rule": (
                f"mean cleaned all-hours price in complete months through {config.calibration_end_year}, "
                "including negative prices"
            ),
            "quote_scenarios": calibration.quote_scenarios.to_dict("records"),
        },
        "inference": {
            "bootstrap_draws": config.bootstrap_draws,
            "seed": config.seed,
            "pooled_month_block_length": config.pooled_block_months,
            "annual_month_block_length": config.annual_block_months,
            "interval_day_block_length": config.interval_block_days,
            "common_resampling": (
                "each price design is resampled once; quote and economic parameter scenarios transform "
                "the same bootstrap moments"
            ),
            "interval_memory_design": (
                "daily counts, sums and sums of squares are resampled without expanding interval matrices"
            ),
        },
        "data_audit": {
            "summary_rows": len(audit.summary),
            "month_coverage_rows": len(audit.month_coverage),
            "exclusion_rows": len(audit.exclusions),
        },
    }
    if contemporary_audit is not None:
        payload["contemporary_validation"] = {
            "path": config.contemporary_price_data_relative_path,
            "sample_start_exclusive": config.contemporary_sample_start,
            "sample_end_inclusive": config.contemporary_sample_end,
            "aggregation": (
                "arithmetic mean of six final non-intervention five-minute "
                "dispatch prices per period-ending half-hour"
            ),
            "calibration": "2019-2023 reference price and quote scenarios frozen",
            "source_series_boundary": (
                "validation input is separately acquired and is not silently "
                "appended to the legacy 2019-2024 source series"
            ),
            "clean_unique_timestamps": int(
                contemporary_audit.value("dataset", "clean_unique_timestamps")
            ),
        }
    if observed_quote is not None:
        payload["observed_contract_application"] = {
            "path": config.base_contract_data_relative_path,
            "selection_rule": (
                "last positive-volume Q1 base-future observation before delivery"
            ),
            "quote_date": observed_quote.quote_date.date().isoformat(),
            "delivery_year": observed_quote.delivery_year,
            "settlement_price_aud_per_mwh": (
                observed_quote.settlement_price_aud_per_mwh
            ),
            "traded_volume_mw": observed_quote.traded_volume_mw,
            "identification_limit": (
                "no matched cap premium is available, so instrument preference "
                "is not identified"
            ),
        }
    return payload


def run_study(
    audit: DataAudit,
    config: ResearchConfig,
    contemporary_audit: DataAudit | None = None,
    contemporary_config: ResearchConfig | None = None,
    observed_quote: ObservedContractQuote | None = None,
) -> StudyOutputs:
    """Run every empirical design once and return one canonical result table."""

    calibration = build_calibration(audit, config)
    engine = _MomentEngine(audit, config)
    rows = [
        *_build_pooled_grid(engine, calibration, config),
        *_build_annual_results(engine, calibration, config),
        *_build_sensitivity_results(engine, calibration, config),
    ]
    if contemporary_audit is not None:
        if contemporary_config is None:
            raise ValueError("contemporary_config is required with contemporary_audit")
        rows.extend(
            _build_contemporary_validation(
                contemporary_audit,
                calibration,
                config,
                contemporary_config,
            )
        )
    contract_application = pd.DataFrame()
    if observed_quote is not None:
        quote_rows, contract_application = _build_observed_quote_application(
            engine,
            calibration,
            config,
            observed_quote,
        )
        rows.extend(quote_rows)
    results = pd.DataFrame(rows)
    results["year"] = pd.array(results["year"], dtype="Int64")
    results = results.sort_values(
        [
            "analysis",
            "regime",
            "year",
            "sensitivity_parameter",
            "strike_aud_per_mwh",
            "alpha_revenue_share",
            "beta",
            "eta",
            "premium_incidence",
            "swap_quote_aud_per_mwh",
        ],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)
    methodology = build_methodology_config(
        audit,
        calibration,
        config,
        contemporary_audit,
        observed_quote,
    )
    return StudyOutputs(
        audit,
        contemporary_audit,
        calibration,
        results,
        contract_application,
        methodology,
    )
