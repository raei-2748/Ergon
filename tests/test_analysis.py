"""Tests for calibration, canonical results, and common resampling."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from ergon import (
    ResearchConfig,
    audit_prices,
    load_observed_base_quote,
    run_study,
)
from ergon.analysis import sensitivity_specs


class CanonicalStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = ResearchConfig.default()
        contemporary_config = replace(
            cls.config,
            sample_start=cls.config.contemporary_sample_start,
            sample_end=cls.config.contemporary_sample_end,
        )
        cls.study = run_study(
            audit_prices(cls.config),
            cls.config,
            audit_prices(
                contemporary_config,
                cls.config.contemporary_price_csv,
            ),
            contemporary_config,
            load_observed_base_quote(
                cls.config.base_contract_csv,
                cls.config.observed_contract_delivery_year,
            ),
        )
        cls.results = cls.study.boundary_results

    def test_fixed_calibration_and_quote_ranges(self) -> None:
        self.assertAlmostEqual(self.study.calibration.reference_price_aud_per_mwh, 64.950012, places=5)
        scenarios = self.study.calibration.quote_scenarios
        evening = scenarios.loc[
            scenarios["regime"].eq("evening_peak"), "swap_quote_aud_per_mwh"
        ]
        midday = scenarios.loc[
            scenarios["regime"].eq("midday_trough"), "swap_quote_aud_per_mwh"
        ]
        self.assertEqual((float(evening.min()), float(evening.max())), (50.0, 225.0))
        self.assertEqual((float(midday.min()), float(midday.max())), (0.0, 100.0))

    def test_one_canonical_result_table_contains_all_designs(self) -> None:
        counts = self.results["analysis"].value_counts().to_dict()
        self.assertEqual(
            counts,
            {
                "pooled_grid": 1170,
                "annual": 156,
                "sensitivity": 18,
                "contemporary_validation": 2,
                "observed_quote_application": 2,
            },
        )
        self.assertEqual(len(self.results), 1348)
        self.assertEqual(
            set(self.results.loc[self.results["is_holdout"], "year"].astype(int)),
            {2024},
        )

    def test_headline_reference_results_match_protected_manuscript_values(self) -> None:
        rows = self.results.loc[
            self.results["analysis"].eq("pooled_grid")
            & self.results["is_headline_parameters"]
            & self.results["is_reference_quote"]
        ].set_index("regime")
        self.assertAlmostEqual(
            rows.loc["evening_peak", "break_even_cap_premium_aud_per_mwh"],
            -8.235273,
            places=6,
        )
        self.assertAlmostEqual(
            rows.loc["midday_trough", "break_even_cap_premium_aud_per_mwh"],
            5.322120,
            places=6,
        )

    def test_annual_reference_intervals_preserve_the_pre_specified_results(self) -> None:
        rows = self.results.loc[
            self.results["analysis"].eq("annual")
            & self.results["is_headline_parameters"]
            & self.results["is_reference_quote"]
        ]
        holdout = rows.loc[rows["year"].eq(2024)].set_index("regime")
        self.assertAlmostEqual(
            holdout.loc["evening_peak", "break_even_cap_premium_aud_per_mwh"],
            -27.958777,
            places=6,
        )
        self.assertAlmostEqual(
            holdout.loc["midday_trough", "break_even_cap_premium_aud_per_mwh"],
            19.627518,
            places=6,
        )

    def test_common_resampling_makes_quote_intervals_exactly_linear(self) -> None:
        rows = self.results.loc[
            self.results["analysis"].eq("annual")
            & self.results["regime"].eq("evening_peak")
            & self.results["year"].eq(2024)
            & self.results["premium_incidence"].eq("premium_passed_through")
        ].sort_values("swap_quote_aud_per_mwh")
        quote_changes = np.diff(rows["swap_quote_aud_per_mwh"])
        for column in (
            "break_even_cap_premium_aud_per_mwh",
            "ci95_low_aud_per_mwh",
            "ci95_high_aud_per_mwh",
        ):
            np.testing.assert_allclose(np.diff(rows[column]), quote_changes, atol=1e-12)

    def test_sensitivity_design_is_declarative_and_non_redundant(self) -> None:
        specs = sensitivity_specs(self.config)
        self.assertEqual(len(specs), 18)
        parameters = {spec.parameter for spec in specs}
        self.assertEqual(
            parameters,
            {
                "complete_month_rule",
                "resolution",
                "calendar_month_block_length",
                "risk_aversion",
                "regime_window",
            },
        )
        self.assertNotIn("strike", parameters)
        self.assertNotIn("pass_through", parameters)

    def test_contemporary_inputs_are_audited_and_do_not_overstate_ranking(self) -> None:
        self.assertEqual(
            self.study.contemporary_audit.value(
                "dataset", "clean_unique_timestamps"
            ),
            26208,
        )
        application = self.study.contract_quote_application
        self.assertEqual(set(application["quote_date"]), {"2025-12-31"})
        self.assertTrue(
            np.allclose(application["observed_swap_quote_aud_per_mwh"], 80.75)
        )
        self.assertTrue(np.allclose(application["traded_volume_mw"], 2.0))
        self.assertEqual(
            set(application["instrument_preference"]),
            {"not_identified_without_matched_cap_premium"},
        )


if __name__ == "__main__":
    unittest.main()
