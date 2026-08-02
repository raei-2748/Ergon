"""Price loading, duplicate resolution, and regime-specific completeness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ResearchConfig


@dataclass(frozen=True)
class DataAudit:
    """Clean prices and separate machine-readable audit tables."""

    prices: pd.DataFrame
    summary: pd.DataFrame
    month_coverage: pd.DataFrame
    exclusions: pd.DataFrame
    complete_months: dict[str, frozenset[pd.Period]]

    def value(self, scope: str, metric: str) -> int | float:
        rows = self.summary.loc[
            self.summary["scope"].eq(scope) & self.summary["metric"].eq(metric), "value"
        ]
        if len(rows) != 1:
            raise KeyError(f"audit metric {scope!r}/{metric!r} is not unique")
        return rows.iloc[0]


def _standardize_source(raw: pd.DataFrame) -> pd.DataFrame:
    source = raw.copy()
    source.columns = [str(column).strip().upper() for column in source.columns]
    missing = {"SETTLEMENTDATE", "RRP"}.difference(source.columns)
    if missing:
        raise ValueError(f"price file is missing required columns: {sorted(missing)}")
    if "INTERVENTION" not in source.columns:
        source["INTERVENTION"] = 0
    source["source_row"] = np.arange(1, len(source) + 1, dtype=int)
    source["timestamp"] = pd.to_datetime(source["SETTLEMENTDATE"], errors="coerce")
    source["rrp"] = pd.to_numeric(source["RRP"], errors="coerce")
    source["intervention"] = pd.to_numeric(source["INTERVENTION"], errors="coerce")
    return source


def expected_timestamps(config: ResearchConfig) -> pd.DataFrame:
    """Return the canonical period-ending half-hour grid for the sample."""

    start = pd.Timestamp(config.sample_start)
    end = pd.Timestamp(config.sample_end)
    expected = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                start + pd.Timedelta(minutes=config.interval_minutes),
                end,
                freq=f"{config.interval_minutes}min",
            )
        }
    )
    expected["interval_start"] = expected["timestamp"] - pd.Timedelta(nanoseconds=1)
    expected["billing_month"] = expected["interval_start"].dt.to_period("M")
    expected["date"] = expected["interval_start"].dt.normalize()
    expected["hour"] = expected["interval_start"].dt.hour.astype(int)
    return expected


def _coverage_for_hours(
    cleaned: pd.DataFrame,
    expected: pd.DataFrame,
    scope: str,
    hours: Iterable[int] | None,
) -> tuple[pd.DataFrame, frozenset[pd.Period], pd.DatetimeIndex]:
    hour_set = None if hours is None else set(hours)
    expected_scope = expected if hour_set is None else expected.loc[expected["hour"].isin(hour_set)]
    observed_scope = cleaned if hour_set is None else cleaned.loc[cleaned["hour"].isin(hour_set)]
    months = pd.PeriodIndex(expected["billing_month"].drop_duplicates().sort_values(), freq="M")
    expected_counts = expected_scope.groupby("billing_month").size().reindex(months, fill_value=0)
    observed_counts = observed_scope.groupby("billing_month").size().reindex(months, fill_value=0)
    missing_counts = expected_counts - observed_counts
    coverage = pd.DataFrame(
        {
            "scope": scope,
            "billing_month": months.astype(str),
            "observed_timestamps": observed_counts.to_numpy(dtype=int),
            "expected_timestamps": expected_counts.to_numpy(dtype=int),
            "missing_timestamps": missing_counts.to_numpy(dtype=int),
            "complete_month": missing_counts.eq(0).to_numpy(dtype=bool),
        }
    )
    complete = frozenset(months[missing_counts.eq(0)])
    missing = pd.DatetimeIndex(
        expected_scope.loc[
            ~expected_scope["timestamp"].isin(observed_scope["timestamp"]), "timestamp"
        ]
    )
    return coverage, complete, missing


def _record_exclusion(
    *,
    reason: str,
    scope: str,
    timestamp: object = "",
    billing_month: object = "",
    source_row: object = "",
    details: object = "",
    action: str,
) -> dict[str, object]:
    return {
        "reason": reason,
        "scope": scope,
        "timestamp": timestamp,
        "billing_month": billing_month,
        "source_row": source_row,
        "details": details,
        "action": action,
    }


def audit_prices(
    config: ResearchConfig,
    csv_path: Path | None = None,
) -> DataAudit:
    """Load and audit half-hourly prices without altering the source file.

    Conflicting prices at one timestamp are all excluded because the source has
    no revision sequence. Caps and other model transformations are not applied
    here.
    """

    path = Path(csv_path or config.price_csv)
    raw = pd.read_csv(path)
    source = _standardize_source(raw)
    expected = expected_timestamps(config)
    expected_index = pd.Index(expected["timestamp"])
    start = pd.Timestamp(config.sample_start)
    end = pd.Timestamp(config.sample_end)

    invalid_timestamp = source["timestamp"].isna()
    invalid_price = source["rrp"].isna()
    intervention = source["intervention"].fillna(1).ne(0)
    in_sample = source["timestamp"].gt(start) & source["timestamp"].le(end)
    aligned = source["timestamp"].isin(expected_index)

    exclusion_rows: list[dict[str, object]] = []
    reason_masks = (
        ("invalid_timestamp", invalid_timestamp, "exclude_invalid_timestamp"),
        ("invalid_price", ~invalid_timestamp & invalid_price, "exclude_invalid_price"),
        (
            "intervention",
            ~invalid_timestamp & ~invalid_price & intervention,
            "exclude_intervention_interval",
        ),
        (
            "out_of_sample",
            ~invalid_timestamp & ~invalid_price & ~intervention & ~in_sample,
            "exclude_out_of_sample_interval",
        ),
        (
            "off_grid_timestamp",
            ~invalid_timestamp & ~invalid_price & ~intervention & in_sample & ~aligned,
            "exclude_timestamp_not_on_half_hour_grid",
        ),
    )
    reason_counts = {reason: int(mask.sum()) for reason, mask, _ in reason_masks}
    for reason, mask, action in reason_masks:
        for row in source.loc[mask, ["source_row", "timestamp"]].itertuples(index=False):
            timestamp = "" if pd.isna(row.timestamp) else pd.Timestamp(row.timestamp).isoformat(sep=" ")
            billing_month = (
                ""
                if not timestamp
                else str((pd.Timestamp(row.timestamp) - pd.Timedelta(nanoseconds=1)).to_period("M"))
            )
            exclusion_rows.append(
                _record_exclusion(
                    reason=reason,
                    scope="all_hours",
                    timestamp=timestamp,
                    billing_month=billing_month,
                    source_row=int(row.source_row),
                    action=action,
                )
            )

    eligible_mask = (
        ~invalid_timestamp & ~invalid_price & ~intervention & in_sample & aligned
    )
    eligible = source.loc[eligible_mask].copy()
    grouped = eligible.groupby("timestamp", sort=True)["rrp"]
    group_sizes = grouped.size()
    distinct_prices = grouped.nunique(dropna=False)
    duplicate_timestamps = group_sizes[group_sizes.gt(1)].index
    conflicting_timestamps = distinct_prices[distinct_prices.gt(1)].index
    exact_duplicate_timestamps = distinct_prices[
        distinct_prices.eq(1) & group_sizes.gt(1)
    ].index

    for timestamp in conflicting_timestamps:
        values = sorted(
            eligible.loc[eligible["timestamp"].eq(timestamp), "rrp"].astype(float).tolist()
        )
        exclusion_rows.append(
            _record_exclusion(
                reason="conflicting_duplicate",
                scope="all_hours",
                timestamp=pd.Timestamp(timestamp).isoformat(sep=" "),
                billing_month=str(
                    (pd.Timestamp(timestamp) - pd.Timedelta(nanoseconds=1)).to_period("M")
                ),
                details=json.dumps(values),
                action="exclude_all_conflicting_records",
            )
        )

    cleaned = (
        eligible.loc[~eligible["timestamp"].isin(conflicting_timestamps)]
        .drop_duplicates("timestamp", keep="first")[["timestamp", "rrp"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    below_floor = int(cleaned["rrp"].lt(config.price_floor_aud_per_mwh).sum())
    cleaned["rrp"] = cleaned["rrp"].clip(lower=config.price_floor_aud_per_mwh)
    cleaned["interval_start"] = cleaned["timestamp"] - pd.Timedelta(nanoseconds=1)
    cleaned["billing_month"] = cleaned["interval_start"].dt.to_period("M")
    cleaned["date"] = cleaned["interval_start"].dt.normalize()
    cleaned["year"] = cleaned["interval_start"].dt.year.astype(int)
    cleaned["month"] = cleaned["interval_start"].dt.month.astype(int)
    cleaned["hour"] = cleaned["interval_start"].dt.hour.astype(int)

    if cleaned["timestamp"].duplicated().any():
        raise ValueError("cleaned price data still contain duplicate timestamps")
    if not cleaned["timestamp"].isin(expected_index).all():
        raise ValueError("cleaned price data contain timestamps outside the canonical grid")

    summary_rows: list[dict[str, object]] = []

    def add_summary(scope: str, metric: str, value: int | float, unit: str, definition: str) -> None:
        summary_rows.append(
            {
                "scope": scope,
                "metric": metric,
                "value": value,
                "unit": unit,
                "definition": definition,
            }
        )

    dataset_metrics = (
        ("source_rows", len(raw), "rows", "rows in the source CSV"),
        (
            "eligible_rows_before_duplicate_resolution",
            len(eligible),
            "rows",
            "valid, non-intervention, in-sample rows on the half-hour grid",
        ),
        ("clean_unique_timestamps", len(cleaned), "timestamps", "retained unique timestamps"),
        ("invalid_timestamp_rows", reason_counts["invalid_timestamp"], "rows", "unparseable timestamps"),
        ("invalid_price_rows", reason_counts["invalid_price"], "rows", "non-numeric prices after valid timestamp parsing"),
        ("intervention_rows_excluded", reason_counts["intervention"], "rows", "intervention records after basic validation"),
        ("out_of_sample_rows_excluded", reason_counts["out_of_sample"], "rows", "otherwise valid timestamps outside the sample"),
        (
            "off_grid_timestamp_rows_excluded",
            reason_counts["off_grid_timestamp"],
            "rows",
            "timestamps not aligned to the expected period-ending grid",
        ),
        ("duplicate_timestamps", len(duplicate_timestamps), "timestamps", "timestamps represented by more than one row"),
        (
            "exact_duplicate_timestamps_collapsed",
            len(exact_duplicate_timestamps),
            "timestamps",
            "duplicate timestamps with one unique price",
        ),
        (
            "conflicting_duplicate_timestamps_excluded",
            len(conflicting_timestamps),
            "timestamps",
            "duplicate timestamps with more than one price",
        ),
        (
            "records_removed_at_conflicting_timestamps",
            int(group_sizes.reindex(conflicting_timestamps).sum()),
            "rows",
            "all rows removed at conflicting timestamps",
        ),
        (
            "prices_clipped_to_market_floor",
            below_floor,
            "prices",
            f"retained prices below {config.price_floor_aud_per_mwh:g} AUD/MWh",
        ),
    )
    for metric, value, unit, definition in dataset_metrics:
        add_summary("dataset", metric, value, unit, definition)

    coverage_frames: list[pd.DataFrame] = []
    complete_months: dict[str, frozenset[pd.Period]] = {}
    scopes: list[tuple[str, tuple[int, ...] | None]] = [("all_hours", None)] + [
        (regime.name, regime.hours) for regime in config.regimes
    ]
    conflict_interval_hours = {
        pd.Timestamp(timestamp): (
            pd.Timestamp(timestamp) - pd.Timedelta(nanoseconds=1)
        ).hour
        for timestamp in conflicting_timestamps
    }
    detailed_missing_scopes = {"all_hours", *config.main_regimes}
    for scope, hours in scopes:
        coverage, complete, missing = _coverage_for_hours(cleaned, expected, scope, hours)
        coverage_frames.append(coverage)
        complete_months[scope] = complete
        hour_set = set(range(24)) if hours is None else set(hours)
        conflict_count = sum(hour in hour_set for hour in conflict_interval_hours.values())
        add_summary(scope, "expected_timestamps", int(coverage["expected_timestamps"].sum()), "timestamps", "expected period-ending timestamps")
        add_summary(scope, "observed_timestamps", int(coverage["observed_timestamps"].sum()), "timestamps", "retained timestamps in the scope")
        add_summary(scope, "missing_timestamps", int(coverage["missing_timestamps"].sum()), "timestamps", "expected timestamps absent after cleaning")
        add_summary(scope, "complete_months", int(coverage["complete_month"].sum()), "months", "months with every expected scope timestamp")
        add_summary(scope, "incomplete_months", int((~coverage["complete_month"]).sum()), "months", "months missing at least one scope timestamp")
        add_summary(scope, "conflicting_duplicate_timestamps", int(conflict_count), "timestamps", "conflicting timestamps falling inside the scope")
        if scope in detailed_missing_scopes:
            for timestamp in missing:
                exclusion_rows.append(
                    _record_exclusion(
                        reason="missing_timestamp",
                        scope=scope,
                        timestamp=pd.Timestamp(timestamp).isoformat(sep=" "),
                        billing_month=str(
                            (pd.Timestamp(timestamp) - pd.Timedelta(nanoseconds=1)).to_period("M")
                        ),
                        details="expected timestamp absent after cleaning",
                        action="mark_month_incomplete_for_scope",
                    )
                )

    summary = pd.DataFrame(summary_rows).sort_values(["scope", "metric"], kind="stable").reset_index(drop=True)
    month_coverage = pd.concat(coverage_frames, ignore_index=True).sort_values(
        ["scope", "billing_month"], kind="stable"
    ).reset_index(drop=True)
    exclusions = pd.DataFrame(
        exclusion_rows,
        columns=["reason", "scope", "timestamp", "billing_month", "source_row", "details", "action"],
    ).sort_values(["reason", "scope", "billing_month", "timestamp", "source_row"], kind="stable").reset_index(drop=True)
    return DataAudit(cleaned, summary, month_coverage, exclusions, complete_months)
