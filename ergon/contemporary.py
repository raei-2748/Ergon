"""Validation of observed contract data used in the contemporary application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ObservedContractQuote:
    """Last positive-volume base-future observation before delivery."""

    quote_date: pd.Timestamp
    region: str
    product: str
    delivery_year: int
    delivery_start: pd.Timestamp
    delivery_end: pd.Timestamp
    settlement_price_aud_per_mwh: float
    traded_volume_mw: float
    source: str


def load_observed_base_quote(
    csv_path: Path,
    delivery_year: int,
) -> ObservedContractQuote:
    """Select the final traded quote before the nominated delivery period."""

    frame = pd.read_csv(csv_path)
    required = {
        "quote_date",
        "region",
        "product",
        "delivery_year",
        "delivery_start",
        "delivery_end",
        "settlement_price_aud_per_mwh",
        "traded_volume_mw",
        "source",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"contract file is missing required columns: {sorted(missing)}")
    for column in ("quote_date", "delivery_start", "delivery_end"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in (
        "delivery_year",
        "settlement_price_aud_per_mwh",
        "traded_volume_mw",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    eligible = frame.loc[
        frame["delivery_year"].eq(delivery_year)
        & frame["quote_date"].lt(frame["delivery_start"])
        & frame["settlement_price_aud_per_mwh"].notna()
        & frame["traded_volume_mw"].gt(0)
    ].sort_values("quote_date", kind="stable")
    if eligible.empty:
        raise ValueError(
            f"no positive-volume pre-delivery quote for delivery year {delivery_year}"
        )
    row = eligible.iloc[-1]
    return ObservedContractQuote(
        quote_date=pd.Timestamp(row["quote_date"]),
        region=str(row["region"]),
        product=str(row["product"]),
        delivery_year=int(row["delivery_year"]),
        delivery_start=pd.Timestamp(row["delivery_start"]),
        delivery_end=pd.Timestamp(row["delivery_end"]),
        settlement_price_aud_per_mwh=float(
            row["settlement_price_aud_per_mwh"]
        ),
        traded_volume_mw=float(row["traded_volume_mw"]),
        source=str(row["source"]),
    )
