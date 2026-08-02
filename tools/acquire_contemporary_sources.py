"""Acquire frozen AEMO and AER inputs for the contemporary validation.

This command is intentionally separate from ``run_analysis.py``.  It performs
network access, records every downloaded source hash, and writes deterministic
local CSV snapshots consumed by the offline research pipeline.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from html import unescape
import io
import json
from pathlib import Path
import re
from urllib.parse import urljoin
from urllib.request import Request, urlopen
import zipfile

import pandas as pd


AEMO_ARCHIVE_ROOT = (
    "https://www.nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM"
)
AER_Q1_BASE_URL = (
    "https://www.aer.gov.au/sites/default/files/2026-04/"
    "AER_Contract%20prices_Daily%20base%20contract%20prices%20and%20volume"
    "%20traded%20SA%20Q1%20DATA_2_20260407173814.CSV"
)
USER_AGENT = "Ergon-research-source-acquisition/1.0"


@dataclass(frozen=True)
class SourceRecord:
    """One immutable upstream object used to build a local snapshot."""

    source: str
    url: str
    sha256: str
    bytes: int
    coverage: str


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=120) as response:
        return response.read()


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _month_range(start: str, end: str) -> pd.PeriodIndex:
    months = pd.period_range(start, end, freq="M")
    if months.empty:
        raise ValueError("the requested month range is empty")
    return months


def _aemo_directory(month: pd.Period) -> str:
    year = month.year
    number = month.month
    return (
        f"{AEMO_ARCHIVE_ROOT}/{year}/MMSDM_{year}_{number:02d}/"
        "MMSDM_Historical_Data_SQLLoader/DATA/"
    )


def _dispatch_price_url(month: pd.Period) -> str:
    directory = _aemo_directory(month)
    listing = _download(directory).decode("utf-8", errors="replace")
    matches = re.findall(
        r'href="([^"]*(?:PUBLIC_DVD_DISPATCHPRICE|'
        r'PUBLIC_ARCHIVE%23DISPATCHPRICE%23FILE01%23)[^"]*\.zip)"',
        listing,
        flags=re.IGNORECASE,
    )
    matches = [
        unescape(match)
        for match in matches
        if "PREDISPATCHPRICE" not in match.upper()
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one DISPATCHPRICE archive for {month}, found {matches}"
        )
    return urljoin(directory, matches[0])


def _parse_dispatch_archive(payload: bytes, month: pd.Period) -> pd.DataFrame:
    records: list[tuple[pd.Timestamp, float]] = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.upper().endswith(".CSV")]
        if len(names) != 1:
            raise RuntimeError(f"{month}: expected one CSV in archive, found {names}")
        with archive.open(names[0]) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
            header: list[str] | None = None
            for row in reader:
                if not row:
                    continue
                if row[0] == "I" and row[1:3] == ["DISPATCH", "PRICE"]:
                    header = row[4:]
                    continue
                if (
                    row[0] != "D"
                    or row[1:3] != ["DISPATCH", "PRICE"]
                    or row[6] != "SA1"
                    or row[8] != "0"
                ):
                    continue
                if header is None:
                    raise RuntimeError(f"{month}: data row appeared before header")
                item = dict(zip(header, row[4:]))
                records.append(
                    (
                        pd.Timestamp(item["SETTLEMENTDATE"]),
                        float(item["RRP"]),
                    )
                )
    frame = pd.DataFrame(records, columns=["timestamp_5min", "rrp"])
    if frame.empty:
        raise RuntimeError(f"{month}: no non-intervention SA1 dispatch prices found")
    if frame["timestamp_5min"].duplicated().any():
        raise RuntimeError(f"{month}: duplicate final dispatch timestamps found")
    return frame.sort_values("timestamp_5min").reset_index(drop=True)


def _aggregate_half_hour(dispatch: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    frame = dispatch.copy()
    frame["SETTLEMENTDATE"] = frame["timestamp_5min"].dt.ceil("30min")
    grouped = frame.groupby("SETTLEMENTDATE", sort=True)["rrp"]
    counts = grouped.size()
    incomplete = int(counts.ne(6).sum())
    complete_index = counts[counts.eq(6)].index
    half_hour = (
        grouped.mean()
        .reindex(complete_index)
        .rename("RRP")
        .reset_index()
    )
    half_hour["INTERVENTION"] = 0
    return half_hour, incomplete


def _normalise_aer_base_quotes(payload: bytes) -> pd.DataFrame:
    wide = pd.read_csv(io.BytesIO(payload))
    rows: list[pd.DataFrame] = []
    products = (2023, 2024, 2025, 2026)
    for offset, delivery_year in enumerate(products):
        date_column = "Settlement day" if offset == 0 else f"Settlement day.{offset}"
        price_column = f"Q1 {delivery_year} ($/MWh)"
        selected = wide[[date_column, price_column]].copy()
        selected.columns = ["quote_date", "settlement_price_aud_per_mwh"]
        selected["delivery_year"] = delivery_year
        selected["traded_volume_mw"] = pd.NA
        if delivery_year == 2026:
            selected["traded_volume_mw"] = pd.to_numeric(
                wide["Q1 2026 (Volume)"], errors="coerce"
            )
        selected["quote_date"] = pd.to_datetime(
            selected["quote_date"], dayfirst=True, errors="coerce"
        )
        selected["settlement_price_aud_per_mwh"] = pd.to_numeric(
            selected["settlement_price_aud_per_mwh"], errors="coerce"
        )
        rows.append(selected.dropna(subset=["quote_date", "settlement_price_aud_per_mwh"]))
    long = pd.concat(rows, ignore_index=True)
    long["region"] = "SA1"
    long["product"] = "Q1 base future"
    long["delivery_start"] = pd.to_datetime(
        long["delivery_year"].astype(str) + "-01-01"
    )
    long["delivery_end"] = pd.to_datetime(
        long["delivery_year"].astype(str) + "-03-31"
    )
    long["source"] = "AER analysis using ASX Energy"
    return long[
        [
            "quote_date",
            "region",
            "product",
            "delivery_year",
            "delivery_start",
            "delivery_end",
            "settlement_price_aud_per_mwh",
            "traded_volume_mw",
            "source",
        ]
    ].sort_values(["delivery_year", "quote_date"], kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-month", default="2025-01")
    parser.add_argument("--end-month", default="2026-06")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    args = parser.parse_args()

    sources: list[SourceRecord] = []
    dispatch_frames: list[pd.DataFrame] = []
    for month in _month_range(args.start_month, args.end_month):
        url = _dispatch_price_url(month)
        payload = _download(url)
        sources.append(
            SourceRecord(
                source="AEMO monthly DISPATCHPRICE archive",
                url=url,
                sha256=_sha256(payload),
                bytes=len(payload),
                coverage=str(month),
            )
        )
        dispatch_frames.append(_parse_dispatch_archive(payload, month))

    dispatch = (
        pd.concat(dispatch_frames, ignore_index=True)
        .drop_duplicates("timestamp_5min", keep="last")
        .sort_values("timestamp_5min")
        .reset_index(drop=True)
    )
    half_hour, incomplete_groups = _aggregate_half_hour(dispatch)

    aer_payload = _download(AER_Q1_BASE_URL)
    sources.append(
        SourceRecord(
            source="AER South Australian Q1 base contract chart data",
            url=AER_Q1_BASE_URL,
            sha256=_sha256(aer_payload),
            bytes=len(aer_payload),
            coverage="Q1 delivery products 2023-2026; data as at 2026-03-31",
        )
    )
    contract_quotes = _normalise_aer_base_quotes(aer_payload)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    price_path = output_dir / "dispatch_sa1_2025_2026_30min.csv"
    quote_path = output_dir / "aer_sa_q1_base_contract_prices.csv"
    manifest_path = output_dir / "contemporary_source_manifest.json"
    half_hour.to_csv(price_path, index=False, float_format="%.8f")
    contract_quotes.to_csv(quote_path, index=False, float_format="%.8f")

    manifest = {
        "schema_version": "1.0",
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_coverage": {
            "start_month": args.start_month,
            "end_month": args.end_month,
        },
        "transformation": {
            "region": "SA1",
            "intervention": 0,
            "price_aggregation": (
                "arithmetic mean of six final five-minute AEMO DISPATCHPRICE RRP "
                "observations assigned to the period-ending half-hour"
            ),
            "incomplete_half_hours_excluded": incomplete_groups,
        },
        "outputs": {
            price_path.name: {
                "sha256": _sha256(price_path.read_bytes()),
                "bytes": price_path.stat().st_size,
                "rows": len(half_hour),
            },
            quote_path.name: {
                "sha256": _sha256(quote_path.read_bytes()),
                "bytes": quote_path.stat().st_size,
                "rows": len(contract_quotes),
            },
        },
        "upstream_sources": [asdict(record) for record in sources],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"WROTE {price_path} ({len(half_hour)} rows)")
    print(f"WROTE {quote_path} ({len(contract_quotes)} rows)")
    print(f"WROTE {manifest_path}")


if __name__ == "__main__":
    main()
