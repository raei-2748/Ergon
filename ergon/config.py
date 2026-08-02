"""Immutable configuration for the Ergon research pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RegimeSpec:
    """Named half-hour window, expressed by interval-start clock hours."""

    name: str
    hours: tuple[int, ...]
    label: str


@dataclass(frozen=True)
class ResearchConfig:
    """All methodological choices required to reproduce the study."""

    project_root: Path
    price_data_relative_path: str = "data/dispatch_sa1_2019_2024_30min.csv"
    contemporary_price_data_relative_path: str = (
        "data/dispatch_sa1_2025_2026_30min.csv"
    )
    base_contract_data_relative_path: str = (
        "data/aer_sa_q1_base_contract_prices.csv"
    )
    contemporary_source_manifest_relative_path: str = (
        "data/contemporary_source_manifest.json"
    )
    results_relative_path: str = "results"
    figures_relative_path: str = "notebooks/outputs/figures"
    sample_start: str = "2019-01-01 00:00:00"
    sample_end: str = "2025-01-01 00:00:00"
    contemporary_sample_start: str = "2025-01-01 00:00:00"
    contemporary_sample_end: str = "2026-07-01 00:00:00"
    observed_contract_delivery_year: int = 2026
    calibration_end_year: int = 2023
    interval_minutes: int = 30
    price_floor_aud_per_mwh: float = -1000.0
    regimes: tuple[RegimeSpec, ...] = (
        RegimeSpec("evening_peak", (16, 17, 18, 19, 20), "Evening peak (16:00-20:59)"),
        RegimeSpec("midday_trough", (10, 11, 12, 13, 14), "Midday trough (10:00-14:59)"),
        RegimeSpec("midday_trough_2hr", (10, 11), "Midday trough (10:00-11:59)"),
        RegimeSpec("solar_peak_flottmann", tuple(range(8, 17)), "Solar peak (08:00-16:59)"),
    )
    main_regimes: tuple[str, ...] = ("evening_peak", "midday_trough")
    operating_margin: float = 0.043
    energy_operating_cost_shares: tuple[float, ...] = (0.05, 0.10, 0.15)
    headline_energy_operating_cost_share: float = 0.15
    betas: tuple[float, ...] = (0.0, 0.08, 0.36)
    etas: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    strikes_aud_per_mwh: tuple[float, ...] = (200.0, 250.0, 300.0, 400.0, 500.0)
    headline_strike_aud_per_mwh: float = 300.0
    headline_beta: float = 0.08
    headline_eta: float = 1.0
    primary_premium_incidence: str = "premium_passed_through"
    premium_incidences: tuple[str, ...] = (
        "premium_passed_through",
        "premium_not_passed_through",
    )
    quote_quantiles: tuple[float, float] = (0.10, 0.90)
    quote_step_aud_per_mwh: float = 25.0
    bootstrap_draws: int = 2_000
    pooled_block_months: int = 3
    annual_block_months: int = 1
    interval_block_days: int = 7
    seed: int = 20260624
    protected_paper_files: tuple[str, ...] = (
        "paper/main.tex",
        "paper/main.pdf",
        "paper/references.bib",
    )

    @classmethod
    def default(cls, project_root: Path | None = None) -> "ResearchConfig":
        root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
        return cls(project_root=root)

    @property
    def price_csv(self) -> Path:
        return self.project_root / self.price_data_relative_path

    @property
    def contemporary_price_csv(self) -> Path:
        return self.project_root / self.contemporary_price_data_relative_path

    @property
    def base_contract_csv(self) -> Path:
        return self.project_root / self.base_contract_data_relative_path

    @property
    def contemporary_source_manifest(self) -> Path:
        return self.project_root / self.contemporary_source_manifest_relative_path

    @property
    def results_dir(self) -> Path:
        return self.project_root / self.results_relative_path

    @property
    def figures_dir(self) -> Path:
        return self.project_root / self.figures_relative_path

    @property
    def headline_alpha_revenue_share(self) -> float:
        return self.headline_energy_operating_cost_share * (1.0 - self.operating_margin)

    @property
    def alpha_revenue_shares(self) -> tuple[float, ...]:
        return tuple(value * (1.0 - self.operating_margin) for value in self.energy_operating_cost_shares)

    @property
    def analysis_years(self) -> tuple[int, ...]:
        start_year = int(self.sample_start[:4])
        end_year = int(self.sample_end[:4])
        return tuple(range(start_year, end_year))

    def regime_hours(self, name: str) -> tuple[int, ...]:
        for regime in self.regimes:
            if regime.name == name:
                return regime.hours
        raise KeyError(f"unknown regime {name!r}")

    def regime_label(self, name: str) -> str:
        for regime in self.regimes:
            if regime.name == name:
                return regime.label
        raise KeyError(f"unknown regime {name!r}")

    def as_serializable_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["project_root"] = "."
        payload["headline_alpha_revenue_share"] = self.headline_alpha_revenue_share
        payload["alpha_revenue_shares"] = list(self.alpha_revenue_shares)
        payload["analysis_years"] = list(self.analysis_years)
        return payload
