"""Offline unit tests for src.analytics.portfolio."""

from __future__ import annotations

import math
from datetime import date, datetime

import pytest

from src.analytics.portfolio import (
    calculate_xirr,
    compute_holdings,
    compute_portfolio_summary,
)


def txn(
    scheme_code: int,
    txn_date: object,
    txn_type: str,
    units: float,
    amount_inr: float,
) -> dict:
    return {
        "scheme_code": scheme_code,
        "txn_date": txn_date,
        "txn_type": txn_type,
        "units": units,
        "amount_inr": amount_inr,
    }


# ---------------------------------------------------------------------------
# calculate_xirr
# ---------------------------------------------------------------------------


def test_xirr_single_year_doubling_is_about_one_hundred_percent() -> None:
    # 2021-01-01 to 2022-01-01 is 365 days, so the rate is slightly above 100%.
    result = calculate_xirr([(date(2021, 1, 1), -1000.0), (date(2022, 1, 1), 2000.0)])
    assert result == pytest.approx(100.095, abs=1e-3)


def test_xirr_multi_cashflow_known_annual_example() -> None:
    # Dates are 4.0 and 8.0 years apart (1461 days per 4-year leap span).
    # -1000 - 1000/(1+r)^4 + 2500/(1+r)^8 = 0
    # With y = (1+r)^4: 1000y^2 + 1000y - 2500 = 0 -> y = (sqrt(11) - 1) / 2.
    cashflows = [
        (date(2020, 1, 1), -1000.0),
        (date(2024, 1, 1), -1000.0),
        (date(2028, 1, 1), 2500.0),
    ]
    expected = ((((11**0.5) - 1.0) / 2.0) ** 0.25 - 1.0) * 100.0
    assert expected == pytest.approx(3.742432, abs=1e-6)
    assert calculate_xirr(cashflows) == pytest.approx(expected, abs=1e-3)


def test_xirr_ignores_cashflow_order() -> None:
    ordered = [
        (date(2020, 1, 1), -1000.0),
        (date(2024, 1, 1), -1000.0),
        (date(2028, 1, 1), 2500.0),
    ]
    shuffled = [ordered[2], ordered[0], ordered[1]]
    assert calculate_xirr(shuffled) == pytest.approx(calculate_xirr(ordered), abs=1e-9)


@pytest.mark.parametrize(
    "cashflows",
    [
        [],
        [(date(2020, 1, 1), -1000.0)],
        [(date(2020, 1, 1), 1000.0), (date(2021, 1, 1), 2000.0)],
        [(date(2020, 1, 1), -1000.0), (date(2021, 1, 1), -2000.0)],
        [(date(2020, 1, 1), -1000.0), (date(2020, 1, 1), 2000.0)],
        [(date(2020, 1, 1), 0.0), (date(2021, 1, 1), 0.0)],
    ],
)
def test_xirr_returns_none_for_unsolvable_cashflows(cashflows: list) -> None:
    assert calculate_xirr(cashflows) is None


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (date(2020, 1, 1), date(2021, 1, 1)),
        (datetime(2020, 1, 1, 9, 30), datetime(2021, 1, 1, 18, 45)),
        ("2020-01-01", "2021-01-01"),
        ("01-01-2020", "01-01-2021"),
    ],
)
def test_xirr_accepts_all_supported_date_formats(start: object, end: object) -> None:
    result = calculate_xirr([(start, -1000.0), (end, 2000.0)])
    # 2020-01-01 to 2021-01-01 is 366 days (leap year).
    expected = (2.0 ** (365.25 / 366.0) - 1.0) * 100.0
    assert result == pytest.approx(expected, abs=1e-3)


def test_xirr_extreme_rate_uses_bisection_fallback() -> None:
    # Near-total loss: -1000 -> +5 after one year (about -99.5%).
    # Newton from the default guess overshoots below -100% and returns None,
    # so calculate_xirr must fall back to the bracketing bisection solver.
    result = calculate_xirr([(date(2021, 1, 1), -1000.0), (date(2022, 1, 1), 5.0)])
    expected = (0.005 ** (365.25 / 365.0) - 1.0) * 100.0
    assert expected == pytest.approx(-99.5018, abs=1e-3)
    assert result == pytest.approx(expected, abs=1e-3)


def test_xirr_rejects_invalid_date_guess_and_amount() -> None:
    with pytest.raises(ValueError, match="Invalid date"):
        calculate_xirr([("not-a-date", -1000.0), (date(2021, 1, 1), 2000.0)])
    with pytest.raises(ValueError, match="guess must be a finite number"):
        calculate_xirr(
            [(date(2020, 1, 1), -1000.0), (date(2021, 1, 1), 2000.0)],
            guess=float("nan"),
        )
    with pytest.raises(ValueError, match="Cashflow amount must be finite"):
        calculate_xirr([(date(2020, 1, 1), -1000.0), (date(2021, 1, 1), float("inf"))])


# ---------------------------------------------------------------------------
# compute_holdings
# ---------------------------------------------------------------------------


def test_compute_holdings_empty_transactions_returns_empty_list() -> None:
    assert compute_holdings([], {}) == []


def test_compute_holdings_multiple_buys_average_cost_gain_and_allocation() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 10.0, 800.0),
        txn(101, date(2024, 6, 1), "BUY", 10.0, 900.0),
        txn(102, date(2024, 1, 1), "BUY", 5.0, 500.0),
    ]
    holdings = compute_holdings(
        transactions,
        latest_navs={101: 100.0, 102: 110.0},
        scheme_names={101: "Fund A"},
        as_of_date=date(2025, 1, 1),
    )

    assert [item["scheme_code"] for item in holdings] == [101, 102]

    fund_a, fund_b = holdings
    assert fund_a["scheme_name"] == "Fund A"
    assert fund_a["units"] == pytest.approx(20.0)
    assert fund_a["avg_cost_nav"] == pytest.approx(85.0)  # 1700 / 20
    assert fund_a["latest_nav"] == pytest.approx(100.0)
    assert fund_a["invested_inr"] == pytest.approx(1700.0)
    assert fund_a["current_value_inr"] == pytest.approx(2000.0)
    assert fund_a["unrealized_gain_inr"] == pytest.approx(300.0)
    assert fund_a["unrealized_return_pct"] == pytest.approx(300.0 / 1700.0 * 100.0)
    assert fund_a["allocation_pct"] == pytest.approx(2000.0 / 2550.0 * 100.0)
    assert fund_a["xirr_pct"] is not None and math.isfinite(fund_a["xirr_pct"])

    assert fund_b["scheme_name"] == "Scheme 102"  # default label
    assert fund_b["units"] == pytest.approx(5.0)
    assert fund_b["avg_cost_nav"] == pytest.approx(100.0)
    assert fund_b["invested_inr"] == pytest.approx(500.0)
    assert fund_b["current_value_inr"] == pytest.approx(550.0)
    assert fund_b["unrealized_gain_inr"] == pytest.approx(50.0)
    assert fund_b["unrealized_return_pct"] == pytest.approx(10.0)
    assert fund_b["allocation_pct"] == pytest.approx(550.0 / 2550.0 * 100.0)
    assert fund_b["xirr_pct"] is not None and math.isfinite(fund_b["xirr_pct"])

    assert sum(item["allocation_pct"] for item in holdings) == pytest.approx(100.0)


def test_compute_holdings_partial_sell_reduces_units_and_cost_proportionally() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 20.0, 1800.0),
        txn(101, date(2024, 6, 1), "SELL", 5.0, 500.0),
    ]
    holdings = compute_holdings(
        transactions,
        latest_navs={101: 100.0},
        as_of_date=date(2025, 1, 1),
    )

    assert len(holdings) == 1
    holding = holdings[0]
    # Average cost 90; selling 5 units removes 450 of cost.
    assert holding["units"] == pytest.approx(15.0)
    assert holding["avg_cost_nav"] == pytest.approx(90.0)
    assert holding["invested_inr"] == pytest.approx(1350.0)
    assert holding["current_value_inr"] == pytest.approx(1500.0)
    assert holding["unrealized_gain_inr"] == pytest.approx(150.0)
    assert holding["unrealized_return_pct"] == pytest.approx(150.0 / 1350.0 * 100.0)
    assert holding["allocation_pct"] == pytest.approx(100.0)
    assert holding["xirr_pct"] is not None and math.isfinite(holding["xirr_pct"])


def test_compute_holdings_transactions_are_processed_in_date_order() -> None:
    # Input order is reversed; the SELL must apply to the January BUY.
    transactions = [
        txn(101, date(2024, 3, 1), "BUY", 10.0, 1200.0),
        txn(101, date(2024, 2, 1), "SELL", 5.0, 400.0),
        txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0),
    ]
    holdings = compute_holdings(
        transactions,
        latest_navs={101: 120.0},
        as_of_date=date(2025, 1, 1),
    )

    assert len(holdings) == 1
    holding = holdings[0]
    assert holding["units"] == pytest.approx(15.0)
    assert holding["invested_inr"] == pytest.approx(1700.0)
    assert holding["avg_cost_nav"] == pytest.approx(1700.0 / 15.0)
    assert holding["current_value_inr"] == pytest.approx(1800.0)
    assert holding["unrealized_gain_inr"] == pytest.approx(100.0)


def test_compute_holdings_full_sell_removes_scheme() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0),
        txn(101, date(2024, 6, 1), "SELL", 10.0, 1200.0),
        txn(102, date(2024, 1, 1), "BUY", 5.0, 500.0),
    ]
    holdings = compute_holdings(
        transactions,
        latest_navs={101: 110.0, 102: 120.0},
        as_of_date=date(2025, 1, 1),
    )

    assert [item["scheme_code"] for item in holdings] == [102]
    assert holdings[0]["invested_inr"] == pytest.approx(500.0)
    assert holdings[0]["current_value_inr"] == pytest.approx(600.0)
    assert holdings[0]["allocation_pct"] == pytest.approx(100.0)


def test_compute_holdings_all_schemes_closed_returns_empty_list() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0),
        txn(101, date(2024, 6, 1), "SELL", 10.0, 1200.0),
    ]
    assert (
        compute_holdings(transactions, latest_navs={101: 110.0}, as_of_date=date(2025, 1, 1))
        == []
    )


def test_compute_holdings_overselling_raises_value_error() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0),
        txn(101, date(2024, 6, 1), "SELL", 11.0, 1200.0),
    ]
    with pytest.raises(ValueError, match="exceeds available"):
        compute_holdings(transactions, latest_navs={101: 110.0})


def test_compute_holdings_sell_without_buy_raises_value_error() -> None:
    transactions = [txn(101, date(2024, 6, 1), "SELL", 1.0, 100.0)]
    with pytest.raises(ValueError, match="exceeds available"):
        compute_holdings(transactions, latest_navs={101: 110.0})


@pytest.mark.parametrize("latest_navs", [{}, {101: None}])
def test_compute_holdings_missing_latest_nav_raises_value_error(latest_navs: dict) -> None:
    transactions = [txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0)]
    with pytest.raises(ValueError, match="Missing latest NAV"):
        compute_holdings(transactions, latest_navs=latest_navs)


@pytest.mark.parametrize("latest_nav", [0.0, -5.0])
def test_compute_holdings_non_positive_latest_nav_raises_value_error(
    latest_nav: float,
) -> None:
    transactions = [txn(101, date(2024, 1, 1), "BUY", 10.0, 1000.0)]
    with pytest.raises(ValueError, match="must be positive"):
        compute_holdings(transactions, latest_navs={101: latest_nav})


# ---------------------------------------------------------------------------
# compute_portfolio_summary
# ---------------------------------------------------------------------------


def test_portfolio_summary_empty_transactions() -> None:
    summary = compute_portfolio_summary([], {}, as_of_date=date(2025, 1, 1))
    assert summary == {
        "total_invested_inr": 0.0,
        "total_current_value_inr": 0.0,
        "total_gain_inr": 0.0,
        "absolute_return_pct": None,
        "portfolio_xirr_pct": None,
        "as_of_date": "2025-01-01",
        "holdings": [],
    }


def test_portfolio_summary_empty_transactions_defaults_as_of_to_today() -> None:
    summary = compute_portfolio_summary([], {})
    assert summary["as_of_date"] == date.today().isoformat()


def test_portfolio_summary_aggregates_multi_scheme_totals() -> None:
    transactions = [
        txn(101, date(2024, 1, 1), "BUY", 10.0, 800.0),
        txn(101, date(2024, 6, 1), "BUY", 10.0, 900.0),
        txn(102, date(2024, 1, 1), "BUY", 5.0, 500.0),
    ]
    summary = compute_portfolio_summary(
        transactions,
        latest_navs={101: 100.0, 102: 110.0},
        scheme_names={101: "Fund A", 102: "Fund B"},
        as_of_date=date(2025, 1, 1),
    )

    assert summary["total_invested_inr"] == pytest.approx(2200.0)
    assert summary["total_current_value_inr"] == pytest.approx(2550.0)
    assert summary["total_gain_inr"] == pytest.approx(350.0)
    assert summary["absolute_return_pct"] == pytest.approx(350.0 / 2200.0 * 100.0)
    assert summary["portfolio_xirr_pct"] is not None
    assert math.isfinite(summary["portfolio_xirr_pct"])
    assert summary["as_of_date"] == "2025-01-01"
    assert [item["scheme_code"] for item in summary["holdings"]] == [101, 102]
    assert sum(item["allocation_pct"] for item in summary["holdings"]) == pytest.approx(100.0)


def test_portfolio_summary_includes_closed_position_cashflows_in_xirr() -> None:
    # Open position: scheme 101, buy 1000 on 2020-01-01, worth 2000 on 2024-01-01.
    # Closed position: scheme 102, buy 1000 on 2020-01-01, sell for 3000 on 2024-01-01.
    # Portfolio flows: -2000 then +5000 four years later.
    # (1+r)^4 = 2.5 -> r = 2.5^0.25 - 1 = 25.7434%.
    transactions = [
        txn(101, date(2020, 1, 1), "BUY", 10.0, 1000.0),
        txn(102, date(2020, 1, 1), "BUY", 10.0, 1000.0),
        txn(102, date(2024, 1, 1), "SELL", 10.0, 3000.0),
    ]
    summary = compute_portfolio_summary(
        transactions,
        latest_navs={101: 200.0, 102: 50.0},
        as_of_date=date(2024, 1, 1),
    )

    assert [item["scheme_code"] for item in summary["holdings"]] == [101]
    assert summary["total_invested_inr"] == pytest.approx(1000.0)
    assert summary["total_current_value_inr"] == pytest.approx(2000.0)
    assert summary["total_gain_inr"] == pytest.approx(1000.0)
    assert summary["absolute_return_pct"] == pytest.approx(100.0)

    expected_xirr = (2.5**0.25 - 1.0) * 100.0
    assert expected_xirr == pytest.approx(25.7434, abs=1e-3)
    assert summary["portfolio_xirr_pct"] == pytest.approx(expected_xirr, abs=1e-3)
    # Ignoring the closed position would give the open-only rate of about 18.92%.
    assert summary["portfolio_xirr_pct"] > (2.0**0.25 - 1.0) * 100.0

    # Open holding XIRR only uses scheme 101 flows: 1000 -> 2000 in 4 years.
    holding = summary["holdings"][0]
    assert holding["xirr_pct"] == pytest.approx((2.0**0.25 - 1.0) * 100.0, abs=1e-3)
    assert summary["as_of_date"] == "2024-01-01"


def test_portfolio_summary_all_positions_closed() -> None:
    transactions = [
        txn(101, date(2020, 1, 1), "BUY", 10.0, 1000.0),
        txn(101, date(2024, 1, 1), "SELL", 10.0, 2000.0),
    ]
    summary = compute_portfolio_summary(
        transactions,
        latest_navs={101: 50.0},
        as_of_date=date(2024, 1, 1),
    )

    assert summary["total_invested_inr"] == pytest.approx(0.0)
    assert summary["total_current_value_inr"] == pytest.approx(0.0)
    assert summary["total_gain_inr"] == pytest.approx(0.0)
    assert summary["absolute_return_pct"] is None
    assert summary["holdings"] == []
    assert summary["portfolio_xirr_pct"] == pytest.approx((2.0**0.25 - 1.0) * 100.0, abs=1e-3)
    assert summary["as_of_date"] == "2024-01-01"


@pytest.mark.parametrize(
    ("as_of_date", "expected_iso", "years"),
    [
        (date(2024, 1, 1), "2024-01-01", 4.0),
        ("2024-01-01", "2024-01-01", 4.0),
        (date(2028, 1, 1), "2028-01-01", 8.0),
        ("2028-01-01", "2028-01-01", 8.0),
    ],
)
def test_portfolio_summary_respects_as_of_date(
    as_of_date: object, expected_iso: str, years: float
) -> None:
    # 1000 grows to 2000; as_of_date controls both the terminal flow and the label.
    transactions = [txn(101, date(2020, 1, 1), "BUY", 10.0, 1000.0)]
    summary = compute_portfolio_summary(
        transactions,
        latest_navs={101: 200.0},
        as_of_date=as_of_date,
    )

    assert summary["as_of_date"] == expected_iso
    assert summary["portfolio_xirr_pct"] == pytest.approx((2.0 ** (1.0 / years) - 1.0) * 100.0, abs=1e-3)
    holding = summary["holdings"][0]
    assert holding["xirr_pct"] == pytest.approx((2.0 ** (1.0 / years) - 1.0) * 100.0, abs=1e-3)
