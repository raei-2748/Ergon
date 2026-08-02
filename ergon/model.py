"""Pure mathematical and resampling functions for the cap-premium boundary."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd


PremiumIncidence = Literal[
    "premium_passed_through",
    "premium_not_passed_through",
]


@dataclass(frozen=True)
class ResampledMoments:
    """Point and bootstrap moments for one statistical design.

    Prices are in AUD/MWh. Variances are in AUD²/MWh². Bootstrap arrays
    contain only the sufficient moments needed by the economic model.
    """

    mean_aud_per_mwh: float
    variance_aud2_per_mwh2: float
    bootstrap_means_aud_per_mwh: NDArray[np.float64]
    bootstrap_variances_aud2_per_mwh2: NDArray[np.float64]
    n_observations: int
    n_resampling_units: int
    block_design: str


@dataclass(frozen=True)
class BoundaryEstimate:
    """Break-even cap premium and percentile interval, in AUD/MWh."""

    premium_aud_per_mwh: float
    ci95_low_aud_per_mwh: float
    ci95_high_aud_per_mwh: float


def alpha_from_operating_cost_share(
    energy_share_operating_cost: float,
    operating_margin: float,
) -> float:
    """Convert an operating-cost share into the model's revenue share."""

    if not 0.0 <= energy_share_operating_cost <= 1.0:
        raise ValueError("energy share of operating cost must lie in [0, 1]")
    if not 0.0 <= operating_margin < 1.0:
        raise ValueError("operating margin must lie in [0, 1)")
    return energy_share_operating_cost * (1.0 - operating_margin)


def cap_price(prices_aud_per_mwh: ArrayLike, strike_aud_per_mwh: float) -> NDArray[np.float64]:
    r"""Settle the cap interval by interval as :math:`C_t(K)=\min(P_t,K)`."""

    prices = np.asarray(prices_aud_per_mwh, dtype=float)
    if not np.isfinite(prices).all() or not math.isfinite(strike_aud_per_mwh):
        raise ValueError("prices and strike must be finite")
    return np.minimum(prices, float(strike_aud_per_mwh))


def exposure_loading(
    alpha_revenue_share: float,
    beta: float,
    reference_price_aud_per_mwh: float,
) -> float:
    r"""Return :math:`\phi=\alpha(1-\beta)/P_0` in MWh/AUD."""

    if not 0.0 <= alpha_revenue_share <= 1.0:
        raise ValueError("alpha revenue share must lie in [0, 1]")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    if reference_price_aud_per_mwh <= 0.0:
        raise ValueError("reference price must be positive")
    return alpha_revenue_share * (1.0 - beta) / reference_price_aud_per_mwh


def premium_loading(
    alpha_revenue_share: float,
    beta: float,
    reference_price_aud_per_mwh: float,
    incidence: PremiumIncidence,
) -> float:
    """Return the revenue loading applied to a cap premium quote."""

    if incidence == "premium_passed_through":
        return exposure_loading(alpha_revenue_share, beta, reference_price_aud_per_mwh)
    if incidence == "premium_not_passed_through":
        if not 0.0 <= alpha_revenue_share <= 1.0:
            raise ValueError("alpha revenue share must lie in [0, 1]")
        if reference_price_aud_per_mwh <= 0.0:
            raise ValueError("reference price must be positive")
        return alpha_revenue_share / reference_price_aud_per_mwh
    raise ValueError(f"unknown premium incidence {incidence!r}")


def certainty_equivalent_gap(
    swap_quote_aud_per_mwh: float,
    cap_quote_aud_per_mwh: float,
    capped_mean_aud_per_mwh: float,
    capped_variance_aud2_per_mwh2: float,
    phi_mwh_per_aud: float,
    premium_phi_mwh_per_aud: float,
    eta: float,
) -> float:
    """Return cap-minus-swap certainty equivalent as a revenue share."""

    if capped_variance_aud2_per_mwh2 < 0.0:
        raise ValueError("capped variance cannot be negative")
    if eta < 0.0 or phi_mwh_per_aud <= 0.0 or premium_phi_mwh_per_aud <= 0.0:
        raise ValueError("loadings must be positive and eta non-negative")
    return float(
        phi_mwh_per_aud * (swap_quote_aud_per_mwh - capped_mean_aud_per_mwh)
        - premium_phi_mwh_per_aud * cap_quote_aud_per_mwh
        - 0.5 * eta * phi_mwh_per_aud**2 * capped_variance_aud2_per_mwh2
    )


def break_even_cap_premium(
    swap_quote_aud_per_mwh: float,
    capped_mean_aud_per_mwh: float,
    capped_variance_aud2_per_mwh2: float,
    phi_mwh_per_aud: float,
    premium_phi_mwh_per_aud: float | None = None,
    eta: float = 1.0,
) -> float:
    """Return the maximum cap premium quote, in AUD/MWh."""

    premium_phi = phi_mwh_per_aud if premium_phi_mwh_per_aud is None else premium_phi_mwh_per_aud
    if capped_variance_aud2_per_mwh2 < 0.0:
        raise ValueError("capped variance cannot be negative")
    if eta < 0.0 or phi_mwh_per_aud <= 0.0 or premium_phi <= 0.0:
        raise ValueError("loadings must be positive and eta non-negative")
    numerator = (
        phi_mwh_per_aud * (swap_quote_aud_per_mwh - capped_mean_aud_per_mwh)
        - 0.5 * eta * phi_mwh_per_aud**2 * capped_variance_aud2_per_mwh2
    )
    return float(numerator / premium_phi)


def quote_slope(
    alpha_revenue_share: float,
    beta: float,
    reference_price_aud_per_mwh: float,
    incidence: PremiumIncidence,
) -> float:
    """Return the exact change in the boundary per AUD/MWh change in swap quote."""

    phi = exposure_loading(alpha_revenue_share, beta, reference_price_aud_per_mwh)
    premium_phi = premium_loading(
        alpha_revenue_share,
        beta,
        reference_price_aud_per_mwh,
        incidence,
    )
    return phi / premium_phi


def _consecutive_block_indices(
    ordinals: NDArray[np.int64],
    block_length: int,
    draws: int,
    seed: int,
) -> NDArray[np.int_]:
    if len(ordinals) == 0 or block_length <= 0 or draws <= 0:
        raise ValueError("bootstrap dimensions must be positive")
    candidates = [
        np.arange(start, start + block_length, dtype=int)
        for start in range(len(ordinals) - block_length + 1)
        if np.array_equal(
            ordinals[start : start + block_length],
            ordinals[start] + np.arange(block_length),
        )
    ]
    if not candidates:
        raise ValueError(f"no complete block of length {block_length} is available")
    blocks = np.stack(candidates)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(len(ordinals) / block_length)
    selected = rng.integers(0, len(blocks), size=(draws, n_blocks))
    return blocks[selected].reshape(draws, -1)[:, : len(ordinals)]


def calendar_month_block_indices(
    periods: Sequence[pd.Period] | pd.PeriodIndex,
    block_months: int,
    draws: int,
    seed: int,
) -> NDArray[np.int_]:
    """Resample only observed blocks of consecutive calendar months."""

    period_index = pd.PeriodIndex(periods, freq="M")
    if not period_index.is_unique or not period_index.is_monotonic_increasing:
        raise ValueError("periods must be unique and increasing")
    return _consecutive_block_indices(period_index.asi8, block_months, draws, seed)


def calendar_day_block_indices(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    block_days: int,
    draws: int,
    seed: int,
) -> NDArray[np.int_]:
    """Resample only observed blocks of consecutive calendar days."""

    date_index = pd.DatetimeIndex(dates).normalize()
    if not date_index.is_unique or not date_index.is_monotonic_increasing:
        raise ValueError("dates must be unique and increasing")
    ordinals = date_index.to_numpy(dtype="datetime64[D]").astype("int64")
    return _consecutive_block_indices(ordinals, block_days, draws, seed)


def moments_from_values(
    values_aud_per_mwh: ArrayLike,
    bootstrap_indices: NDArray[np.int_],
    block_design: str,
) -> ResampledMoments:
    """Compute point and bootstrap moments for equally weighted observations."""

    values = np.asarray(values_aud_per_mwh, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite one-dimensional sample of length at least two")
    if bootstrap_indices.ndim != 2 or bootstrap_indices.shape[1] != len(values):
        raise ValueError("bootstrap indices must align with the sample length")
    samples = values[bootstrap_indices]
    return ResampledMoments(
        mean_aud_per_mwh=float(values.mean()),
        variance_aud2_per_mwh2=float(values.var()),
        bootstrap_means_aud_per_mwh=samples.mean(axis=1),
        bootstrap_variances_aud2_per_mwh2=samples.var(axis=1),
        n_observations=len(values),
        n_resampling_units=len(values),
        block_design=block_design,
    )


def moments_from_group_statistics(
    counts: ArrayLike,
    sums: ArrayLike,
    sums_of_squares: ArrayLike,
    bootstrap_indices: NDArray[np.int_],
    block_design: str,
) -> ResampledMoments:
    """Compute moments without expanding resampled interval observations."""

    count_values = np.asarray(counts, dtype=float)
    sum_values = np.asarray(sums, dtype=float)
    square_values = np.asarray(sums_of_squares, dtype=float)
    if not (count_values.ndim == sum_values.ndim == square_values.ndim == 1):
        raise ValueError("group statistics must be one-dimensional")
    if not (len(count_values) == len(sum_values) == len(square_values)) or len(count_values) < 2:
        raise ValueError("group statistics must be aligned and contain at least two groups")
    if (count_values <= 0).any() or not np.isfinite(
        np.concatenate([count_values, sum_values, square_values])
    ).all():
        raise ValueError("group statistics must be finite and counts positive")
    if bootstrap_indices.ndim != 2 or bootstrap_indices.shape[1] != len(count_values):
        raise ValueError("bootstrap indices must align with the number of groups")

    total_count = float(count_values.sum())
    total_sum = float(sum_values.sum())
    total_squares = float(square_values.sum())
    point_mean = total_sum / total_count
    point_variance = max(0.0, total_squares / total_count - point_mean**2)

    sampled_counts = count_values[bootstrap_indices].sum(axis=1)
    sampled_sums = sum_values[bootstrap_indices].sum(axis=1)
    sampled_squares = square_values[bootstrap_indices].sum(axis=1)
    sampled_means = sampled_sums / sampled_counts
    sampled_variances = np.maximum(
        0.0,
        sampled_squares / sampled_counts - sampled_means**2,
    )
    return ResampledMoments(
        mean_aud_per_mwh=point_mean,
        variance_aud2_per_mwh2=point_variance,
        bootstrap_means_aud_per_mwh=sampled_means,
        bootstrap_variances_aud2_per_mwh2=sampled_variances,
        n_observations=int(total_count),
        n_resampling_units=len(count_values),
        block_design=block_design,
    )


def estimate_boundary(
    moments: ResampledMoments,
    swap_quote_aud_per_mwh: float,
    alpha_revenue_share: float,
    beta: float,
    eta: float,
    reference_price_aud_per_mwh: float,
    incidence: PremiumIncidence,
) -> BoundaryEstimate:
    """Transform fixed statistical moments into a break-even pricing boundary."""

    phi = exposure_loading(alpha_revenue_share, beta, reference_price_aud_per_mwh)
    premium_phi = premium_loading(
        alpha_revenue_share,
        beta,
        reference_price_aud_per_mwh,
        incidence,
    )
    point = break_even_cap_premium(
        swap_quote_aud_per_mwh,
        moments.mean_aud_per_mwh,
        moments.variance_aud2_per_mwh2,
        phi,
        premium_phi,
        eta,
    )
    draws = (
        phi * (swap_quote_aud_per_mwh - moments.bootstrap_means_aud_per_mwh)
        - 0.5 * eta * phi**2 * moments.bootstrap_variances_aud2_per_mwh2
    ) / premium_phi
    low, high = np.percentile(draws, [2.5, 97.5])
    return BoundaryEstimate(point, float(low), float(high))
