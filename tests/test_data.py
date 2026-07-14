"""Tests for price cleaning and regime-specific completeness."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from ergon import ResearchConfig, audit_prices


class CanonicalDataAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = ResearchConfig.default()
        cls.audit = audit_prices(cls.config)

    def test_duplicate_and_conflict_counts(self) -> None:
        self.assertEqual(int(self.audit.value("dataset", "source_rows")), 104660)
        self.assertEqual(int(self.audit.value("dataset", "duplicate_timestamps")), 38)
        self.assertEqual(
            int(self.audit.value("dataset", "conflicting_duplicate_timestamps_excluded")),
            38,
        )
        self.assertEqual(int(self.audit.value("dataset", "clean_unique_timestamps")), 104583)

    def test_regime_specific_completeness(self) -> None:
        self.assertEqual(int(self.audit.value("evening_peak", "missing_timestamps")), 139)
        self.assertEqual(int(self.audit.value("midday_trough", "missing_timestamps")), 137)
        self.assertEqual(int(self.audit.value("evening_peak", "complete_months")), 66)
        self.assertEqual(int(self.audit.value("midday_trough", "complete_months")), 69)
        self.assertNotEqual(
            self.audit.complete_months["evening_peak"],
            self.audit.complete_months["midday_trough"],
        )

    def test_audit_outputs_are_separated_by_purpose(self) -> None:
        self.assertEqual(
            list(self.audit.month_coverage.columns),
            [
                "scope",
                "billing_month",
                "observed_timestamps",
                "expected_timestamps",
                "missing_timestamps",
                "complete_month",
            ],
        )
        self.assertIn("conflicting_duplicate", set(self.audit.exclusions["reason"]))
        self.assertNotIn("timestamp", self.audit.summary.columns)


class SyntheticCleaningTests(unittest.TestCase):
    def test_conflicts_are_excluded_exact_duplicates_collapse_and_off_grid_rows_drop(self) -> None:
        frame = pd.DataFrame(
            {
                "SETTLEMENTDATE": [
                    "2019-01-01 00:30:00",
                    "2019-01-01 00:30:00",
                    "2019-01-01 01:00:00",
                    "2019-01-01 01:00:00",
                    "2019-01-01 00:45:00",
                ],
                "RRP": [10.0, 20.0, 30.0, 30.0, 99.0],
                "INTERVENTION": [0, 0, 0, 0, 0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "prices.csv"
            frame.to_csv(path, index=False)
            config = replace(
                ResearchConfig.default(root),
                sample_start="2019-01-01 00:00:00",
                sample_end="2019-01-01 01:00:00",
            )
            audit = audit_prices(config, path)
        self.assertEqual(len(audit.prices), 1)
        self.assertEqual(float(audit.prices.iloc[0]["rrp"]), 30.0)
        self.assertEqual(int(audit.value("dataset", "off_grid_timestamp_rows_excluded")), 1)
        self.assertEqual(int(audit.value("dataset", "exact_duplicate_timestamps_collapsed")), 1)
        self.assertEqual(
            int(audit.value("dataset", "conflicting_duplicate_timestamps_excluded")),
            1,
        )


if __name__ == "__main__":
    unittest.main()
