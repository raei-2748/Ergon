"""Tests for the mathematical and resampling core."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ergon.model import (
    alpha_from_operating_cost_share,
    break_even_cap_premium,
    calendar_day_block_indices,
    calendar_month_block_indices,
    cap_price,
    certainty_equivalent_gap,
    exposure_loading,
    moments_from_group_statistics,
    premium_loading,
    quote_slope,
)


class FormulaTests(unittest.TestCase):
    def test_alpha_is_revenue_share(self) -> None:
        alpha = alpha_from_operating_cost_share(0.15, 0.043)
        self.assertAlmostEqual(alpha, 0.14355)
        self.assertAlmostEqual(alpha / (1.0 - 0.043), 0.15)

    def test_cap_is_applied_before_aggregation(self) -> None:
        prices = np.array([0.0, 600.0])
        self.assertEqual(float(cap_price(prices, 300.0).mean()), 150.0)
        self.assertEqual(min(float(prices.mean()), 300.0), 300.0)

    def test_break_even_identity_under_both_incidence_rules(self) -> None:
        mean, variance = 60.0, 400.0
        phi = exposure_loading(0.14355, 0.08, 90.0)
        for incidence in ("premium_passed_through", "premium_not_passed_through"):
            premium_phi = premium_loading(0.14355, 0.08, 90.0, incidence)
            q_star = break_even_cap_premium(
                150.0,
                mean,
                variance,
                phi,
                premium_phi,
                1.0,
            )
            gap = certainty_equivalent_gap(
                150.0,
                q_star,
                mean,
                variance,
                phi,
                premium_phi,
                1.0,
            )
            self.assertLess(abs(gap), 1e-12)

    def test_quote_slopes_match_premium_incidence(self) -> None:
        self.assertAlmostEqual(
            quote_slope(0.14355, 0.08, 90.0, "premium_passed_through"),
            1.0,
        )
        self.assertAlmostEqual(
            quote_slope(0.14355, 0.08, 90.0, "premium_not_passed_through"),
            0.92,
        )


class CalendarBootstrapTests(unittest.TestCase):
    def test_month_blocks_are_calendar_consecutive(self) -> None:
        periods = pd.PeriodIndex(
            ["2020-01", "2020-02", "2020-03", "2020-05", "2020-06", "2020-07"],
            freq="M",
        )
        indices = calendar_month_block_indices(periods, 3, 100, 123)
        for row in indices:
            for start in range(0, len(row), 3):
                chunk = row[start : start + 3]
                if len(chunk) == 3:
                    ordinals = periods[chunk].asi8
                    self.assertTrue(np.array_equal(np.diff(ordinals), np.ones(2)))
                    self.assertFalse({2, 3}.issubset(set(chunk.tolist())))

    def test_day_blocks_are_calendar_consecutive(self) -> None:
        dates = pd.to_datetime(
            ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05", "2024-01-06"]
        )
        indices = calendar_day_block_indices(dates, 2, 50, 321)
        for row in indices:
            for start in range(0, len(row), 2):
                chunk = row[start : start + 2]
                if len(chunk) == 2:
                    self.assertEqual((dates[chunk[1]] - dates[chunk[0]]).days, 1)

    def test_sufficient_statistics_match_expanded_interval_samples(self) -> None:
        groups = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        indices = np.array([[0, 1, 2], [2, 2, 0], [1, 0, 1]], dtype=int)
        moments = moments_from_group_statistics(
            counts=np.full(3, 2),
            sums=groups.sum(axis=1),
            sums_of_squares=(groups**2).sum(axis=1),
            bootstrap_indices=indices,
            block_design="test",
        )
        expanded = groups[indices].reshape(len(indices), -1)
        np.testing.assert_allclose(moments.bootstrap_means_aud_per_mwh, expanded.mean(axis=1))
        np.testing.assert_allclose(
            moments.bootstrap_variances_aud2_per_mwh2,
            expanded.var(axis=1),
        )
        self.assertEqual(moments.n_observations, 6)
        self.assertEqual(moments.n_resampling_units, 3)


if __name__ == "__main__":
    unittest.main()
