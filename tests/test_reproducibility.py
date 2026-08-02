"""End-to-end reproducibility test on a temporary fixture project."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ergon import ResearchConfig, audit_prices, publish_study, run_study, verify_manifest


def _write_fixture_prices(path: Path) -> None:
    timestamps = pd.date_range(
        "2020-01-01 00:30:00",
        "2022-01-01 00:00:00",
        freq="30min",
    )
    interval_start = timestamps - pd.Timedelta(nanoseconds=1)
    hours = interval_start.hour.to_numpy()
    days = interval_start.dayofyear.to_numpy()
    prices = 65.0 + 8.0 * np.sin(2.0 * np.pi * hours / 24.0)
    prices += np.where((hours >= 16) & (hours <= 20), 55.0 + (days % 13) * 3.0, 0.0)
    prices += np.where((hours >= 10) & (hours <= 14), -70.0 + (days % 7) * 2.0, 0.0)
    frame = pd.DataFrame(
        {
            "SETTLEMENTDATE": timestamps,
            "RRP": prices,
            "INTERVENTION": 0,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


class EndToEndReproducibilityTests(unittest.TestCase):
    def test_clean_build_is_deterministic_and_manifest_verified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                ResearchConfig.default(root),
                sample_start="2020-01-01 00:00:00",
                sample_end="2022-01-01 00:00:00",
                calibration_end_year=2020,
                bootstrap_draws=20,
                interval_block_days=2,
                strikes_aud_per_mwh=(200.0, 300.0),
                energy_operating_cost_shares=(0.10, 0.15),
                betas=(0.0, 0.08),
                etas=(1.0, 2.0),
            )
            _write_fixture_prices(config.price_csv)

            first = run_study(audit_prices(config), config)
            self.assertGreater(publish_study(first, config), 0)
            first_manifest = json.loads((config.results_dir / "run_manifest.json").read_text())
            first_hashes = {
                item["path"]: item["sha256"] for item in first_manifest["artifacts"]
            }

            second = run_study(audit_prices(config), config)
            self.assertEqual(publish_study(second, config), verify_manifest(config))
            second_manifest = json.loads((config.results_dir / "run_manifest.json").read_text())
            second_hashes = {
                item["path"]: item["sha256"] for item in second_manifest["artifacts"]
            }
            self.assertEqual(first_hashes, second_hashes)
            self.assertEqual(
                {path.name for path in config.results_dir.iterdir()},
                {
                    "boundary_results.csv",
                    "data_audit_summary.csv",
                    "data_month_coverage.csv",
                    "data_exclusions.csv",
                    "contemporary_data_audit_summary.csv",
                    "contemporary_data_month_coverage.csv",
                    "contemporary_data_exclusions.csv",
                    "contract_quote_application.csv",
                    "methodology_config.json",
                    "run_manifest.json",
                },
            )


if __name__ == "__main__":
    unittest.main()
