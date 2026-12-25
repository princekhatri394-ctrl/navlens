"""Offline unit tests for src.analytics.metrics."""

from __future__ import annotations

import math
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from src.analytics.metrics import (
    TRAILING_PERIODS,
    calculate_cagr,
    calculate_max_drawdown,
    calculate_trailing_return,
    calculate_volatility,
    compute_fund_metrics,
    to_nav_dataframe,
)


def make_df(rows: list[tuple[object, float]]) -> pd.DataFrame:
    """Build a NAV DataFrame from (date, nav) pairs through the public parser."""
    return to_nav_dataframe([{"nav_date": d, "nav": v} for d, v in rows])


# ---------------------------------------------------------------------------
# to_nav_dataframe
# ---------------------------------------------------------------------------


def test_to_nav_dataframe_sorts_and_deduplicates_last_wins() -> None:
    df = make_df(
        [
            ("01-02-2020", 105.0),
            ("2020-01-01", 100.0),
            ("2020-02-01", 110.0),
        ]
    )
    assert list(df["nav"]) == [100.0, 110.0]
    assert list(df["nav_date"].dt.strftime("%Y-%m-%d")) == ["2020-01-01", "2020-02-01"]


def test_to_nav_dataframe_accepts_all_date_and_record_types() -> None:
    df = to_nav_dataframe(
        [
            {"nav_date": date(2020, 1, 1), "nav": 100},
            {"nav_date": datetime(2020, 1, 2, 15, 45), "nav": "101.5"},
            {"nav_date": "03-01-2020", "nav": 102},
            {"nav_date": "2020-01-04", "nav": 103},
            SimpleNamespace(nav_date=pd.Timestamp("2020-01-05 10:00"), nav=104),
        ]
    )
    assert list(df["nav"]) == [100.0, 101.5, 102.0, 103.0, 104.0]
    assert list(df["nav_date"].dt.strftime("%Y-%m-%d")) == [
        "2020-01-01",
        "2020-01-02",
        "2020-01-03",
        "2020-01-04",
        "2020-01-05",
    ]


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"nav_date": "2020-01-01"}],
        [SimpleNamespace(nav=100.0)],
        [{"nav_date": "2020-01-01", "nav": 0}],
        [{"nav_date": "2020-01-01", "nav": -5}],
        [{"nav_date": "2020-01-01", "nav": True}],
        [{"nav_date": "2020-01-01", "nav": "abc"}],
        [{"nav_date": "2020-01-01", "nav": float("nan")}],
        [{"nav_date": "not-a-date", "nav": 100}],
    ],
)
def test_to_nav_dataframe_rejects_bad_input(records: list) -> None:
    with pytest.raises(ValueError):
        to_nav_dataframe(records)


def test_missing_columns_raise_value_error() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        calculate_max_drawdown(pd.DataFrame({"nav": [100.0, 110.0]}))


# ---------------------------------------------------------------------------
# Trailing returns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start_nav", "end_nav", "expected_pct"),
    [
        (100.0, 110.0, 10.0),
        (100.0, 120.0, 20.0),
        (100.0, 100.0, 0.0),
    ],
)
def test_trailing_return_exact_one_year(
    start_nav: float, end_nav: float, expected_pct: float
) -> None:
    df = make_df([("2020-01-01", start_nav), ("2021-01-01", end_nav)])
    assert calculate_trailing_return(df, "1Y") == pytest.approx(expected_pct, abs=1e-9)
    assert calculate_trailing_return(df, "MAX") == pytest.approx(expected_pct, abs=1e-9)


def test_trailing_return_three_year_exact() -> None:
    df = make_df([("2017-01-01", 100.0), ("2020-01-01", 133.1)])
    assert calculate_trailing_return(df, "3Y") == pytest.approx(33.1, abs=1e-9)


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        ("1M", 10.0),
        ("3M", 10.0),
        ("6M", None),
        ("1Y", None),
        ("3Y", None),
        ("5Y", None),
        ("MAX", 10.0),
    ],
)
def test_trailing_return_with_insufficient_history(period: str, expected: float | None) -> None:
    df = make_df([("2020-01-01", 100.0), ("2020-06-01", 110.0)])
    result = calculate_trailing_return(df, period)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected, abs=1e-9)


def test_trailing_return_unsorted_input_gives_same_result() -> None:
    df = make_df([("2021-01-01", 120.0), ("2020-01-01", 100.0)])
    assert calculate_trailing_return(df, "1Y") == pytest.approx(20.0, abs=1e-9)


def test_trailing_return_rejects_unsupported_period() -> None:
    df = make_df([("2020-01-01", 100.0), ("2021-01-01", 110.0)])
    with pytest.raises(ValueError, match="Unsupported period"):
        calculate_trailing_return(df, "2Y")


def test_trailing_return_single_point_and_empty_return_none() -> None:
    single = make_df([("2020-01-01", 100.0)])
    empty = pd.DataFrame(columns=["nav_date", "nav"])
    for period in TRAILING_PERIODS:
        assert calculate_trailing_return(single, period) is None
        assert calculate_trailing_return(empty, period) is None


# ---------------------------------------------------------------------------
# CAGR
# ---------------------------------------------------------------------------


def test_cagr_four_year_exact_twenty_percent() -> None:
    # 2020-01-01 to 2024-01-01 is 1461 days = exactly 4.0 years at 365.25.
    df = make_df([("2020-01-01", 100.0), ("2024-01-01", 100.0 * 1.2**4)])
    assert calculate_cagr(df) == pytest.approx(20.0, abs=1e-9)
    assert calculate_cagr(df, 4.0) == pytest.approx(20.0, abs=1e-9)


def test_cagr_four_year_doubling() -> None:
    df = make_df([("2020-01-01", 100.0), ("2024-01-01", 200.0)])
    assert calculate_cagr(df) == pytest.approx((2**0.25 - 1) * 100.0, abs=1e-9)
    assert calculate_cagr(df, 4.0) == pytest.approx((2**0.25 - 1) * 100.0, abs=1e-9)


def test_cagr_flat_nav_is_zero() -> None:
    df = make_df([("2020-01-01", 100.0), ("2024-01-01", 100.0)])
    assert calculate_cagr(df) == pytest.approx(0.0, abs=1e-9)


def test_cagr_short_history() -> None:
    # 152 days from 2020-01-01 to 2020-06-01.
    df = make_df([("2020-01-01", 100.0), ("2020-06-01", 110.0)])
    assert calculate_cagr(df, 1.0) is None
    expected = (1.1 ** (365.25 / 152) - 1.0) * 100.0
    assert calculate_cagr(df) == pytest.approx(expected, abs=1e-6)


def test_cagr_single_point_and_empty_return_none() -> None:
    assert calculate_cagr(make_df([("2020-01-01", 100.0)])) is None
    assert calculate_cagr(pd.DataFrame(columns=["nav_date", "nav"])) is None


@pytest.mark.parametrize("years", [0.0, -1.0, float("nan"), float("inf")])
def test_cagr_rejects_invalid_years(years: float) -> None:
    df = make_df([("2020-01-01", 100.0), ("2024-01-01", 200.0)])
    with pytest.raises(ValueError, match="years must be a positive number"):
        calculate_cagr(df, years)


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------


def test_volatility_constant_nav_is_zero() -> None:
    df = make_df(
        [
            ("2020-01-01", 100.0),
            ("2020-01-02", 100.0),
            ("2020-01-03", 100.0),
            ("2020-01-04", 100.0),
        ]
    )
    assert calculate_volatility(df) == pytest.approx(0.0, abs=1e-12)


def test_volatility_known_two_return_series() -> None:
    # Returns are exactly +10% and -10%, so sample std = sqrt(0.02).
    df = make_df([("2020-01-01", 100.0), ("2020-01-02", 110.0), ("2020-01-03", 99.0)])
    expected = math.sqrt(0.02) * math.sqrt(252) * 100.0
    assert calculate_volatility(df) == pytest.approx(expected, rel=1e-9)


def test_volatility_fluctuating_series_is_positive_and_scales_with_trading_days() -> None:
    df = make_df(
        [
            ("2020-01-01", 100.0),
            ("2020-01-02", 105.0),
            ("2020-01-03", 98.0),
            ("2020-01-04", 111.0),
        ]
    )
    annual = calculate_volatility(df, trading_days=252)
    quarterly = calculate_volatility(df, trading_days=63)
    assert annual > 0.0
    assert quarterly > 0.0
    assert annual == pytest.approx(quarterly * 2.0, rel=1e-9)


def test_volatility_needs_at_least_two_returns() -> None:
    two_points = make_df([("2020-01-01", 100.0), ("2020-01-02", 110.0)])
    single = make_df([("2020-01-01", 100.0)])
    empty = pd.DataFrame(columns=["nav_date", "nav"])
    assert calculate_volatility(two_points) is None
    assert calculate_volatility(single) is None
    assert calculate_volatility(empty) is None


@pytest.mark.parametrize("trading_days", [0, -1])
def test_volatility_rejects_non_positive_trading_days(trading_days: int) -> None:
    df = make_df([("2020-01-01", 100.0), ("2020-01-02", 110.0)])
    with pytest.raises(ValueError, match="trading_days must be positive"):
        calculate_volatility(df, trading_days=trading_days)


# ---------------------------------------------------------------------------
# Max drawdown
# ---------------------------------------------------------------------------


def test_max_drawdown_monotonically_rising_is_zero() -> None:
    df = make_df([("2020-01-01", 100.0), ("2020-01-02", 110.0), ("2020-01-03", 120.0)])
    assert calculate_max_drawdown(df) == pytest.approx(0.0, abs=1e-12)


def test_max_drawdown_known_peak_to_trough_drop() -> None:
    # Peak 120, then 90 -> 90 / 120 - 1 = -25%.
    df = make_df(
        [
            ("2020-01-01", 100.0),
            ("2020-01-02", 120.0),
            ("2020-01-03", 90.0),
            ("2020-01-04", 110.0),
        ]
    )
    assert calculate_max_drawdown(df) == pytest.approx(-25.0, abs=1e-9)


def test_max_drawdown_uses_deepest_drop() -> None:
    # Deepest trough: 65 / 150 - 1.
    df = make_df(
        [
            ("2020-01-01", 100.0),
            ("2020-01-02", 150.0),
            ("2020-01-03", 120.0),
            ("2020-01-04", 130.0),
            ("2020-01-05", 65.0),
        ]
    )
    assert calculate_max_drawdown(df) == pytest.approx((65.0 / 150.0 - 1.0) * 100.0, abs=1e-9)


def test_max_drawdown_single_point_and_empty() -> None:
    assert calculate_max_drawdown(make_df([("2020-01-01", 100.0)])) == pytest.approx(0.0)
    assert calculate_max_drawdown(pd.DataFrame(columns=["nav_date", "nav"])) is None


# ---------------------------------------------------------------------------
# compute_fund_metrics
# ---------------------------------------------------------------------------


def test_compute_fund_metrics_structure_and_values() -> None:
    records = [
        {"nav_date": "2020-01-01", "nav": 100.0},
        {"nav_date": "2020-02-01", "nav": 105.0},
        {"nav_date": "2021-01-01", "nav": 120.0},
    ]
    metrics = compute_fund_metrics(records)

    assert metrics["start_date"] == "2020-01-01"
    assert metrics["end_date"] == "2021-01-01"
    assert metrics["latest_nav"] == pytest.approx(120.0)
    assert set(metrics["trailing_returns"]) == set(TRAILING_PERIODS)
    assert metrics["trailing_returns"]["1Y"] == pytest.approx(20.0, abs=1e-9)
    assert metrics["trailing_returns"]["MAX"] == pytest.approx(20.0, abs=1e-9)
    assert metrics["trailing_returns"]["3Y"] is None

    # 2020-01-01 to 2021-01-01 is 366 days.
    expected_cagr = (1.2 ** (365.25 / 366) - 1.0) * 100.0
    assert metrics["cagr_1y"] == pytest.approx(expected_cagr, abs=1e-6)
    assert metrics["cagr_max"] == pytest.approx(expected_cagr, abs=1e-6)
    assert metrics["cagr_3y"] is None
    assert metrics["cagr_5y"] is None
    assert metrics["volatility_pct"] is not None and metrics["volatility_pct"] > 0.0
    assert metrics["max_drawdown_pct"] == pytest.approx(0.0, abs=1e-12)


def test_compute_fund_metrics_empty_records_raise_value_error() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        compute_fund_metrics([])
