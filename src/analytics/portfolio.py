"""Deterministic portfolio holdings, valuation, and XIRR calculations."""

from __future__ import annotations

import argparse
import math
from datetime import date, datetime
from typing import Any

DAYS_PER_YEAR = 365.25
MIN_RATE = -1.0 + 1e-12
RATE_TOLERANCE = 1e-12
MAX_ITERATIONS = 200
BISECTION_STEPS = 200
BISECTION_GRID: tuple[float, ...] = (
    -0.999999,
    -0.9999,
    -0.99,
    -0.95,
    -0.9,
    -0.75,
    -0.5,
    -0.25,
    -0.1,
    -0.01,
    0.0,
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    100.0,
    1000.0,
    1e4,
    1e6,
)


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
        try:
            return datetime.strptime(text, "%d-%m-%Y").date()
        except ValueError as exc:
            raise ValueError(f"Invalid date: {value!r}") from exc
    raise ValueError(f"Invalid date: {value!r}")


def _npv(rate: float, times: list[float], amounts: list[float]) -> float:
    base = 1.0 + rate
    total = 0.0
    for amount, years in zip(amounts, times):
        try:
            term = amount / base**years
        except (OverflowError, ZeroDivisionError):
            term = math.copysign(math.inf, amount)
        total += term
    return total


def _solve_newton(times: list[float], amounts: list[float], guess: float) -> float | None:
    rate = guess if guess > MIN_RATE else 0.1
    scale = max(math.fsum(abs(a) for a in amounts), 1.0)
    for _ in range(MAX_ITERATIONS):
        if not math.isfinite(rate) or rate <= MIN_RATE:
            return None
        base = 1.0 + rate
        value = _npv(rate, times, amounts)
        if not math.isfinite(value):
            return None
        if abs(value) <= 1e-12 * scale:
            return rate
        try:
            slope = math.fsum(
                -years * amount / base ** (years + 1.0)
                for amount, years in zip(amounts, times)
            )
        except (OverflowError, ZeroDivisionError):
            return None
        if not math.isfinite(slope) or abs(slope) < 1e-18:
            return None
        next_rate = rate - value / slope
        if not math.isfinite(next_rate) or next_rate <= MIN_RATE:
            return None
        if abs(next_rate - rate) <= RATE_TOLERANCE:
            rate = next_rate
            break
        rate = next_rate
    final_value = _npv(rate, times, amounts)
    if not math.isfinite(final_value) or abs(final_value) > 1e-6 * scale:
        return None
    return rate


def _solve_bisection(times: list[float], amounts: list[float]) -> float | None:
    previous_rate: float | None = None
    previous_value = 0.0
    bracket: tuple[float, float] | None = None
    for rate in BISECTION_GRID:
        value = _npv(rate, times, amounts)
        if not math.isfinite(value):
            previous_rate = None
            continue
        if value == 0.0:
            return rate
        if previous_rate is not None and (previous_value < 0) != (value < 0):
            bracket = (previous_rate, rate)
            break
        previous_rate = rate
        previous_value = value
    if bracket is None:
        return None

    low, high = bracket
    low_value = _npv(low, times, amounts)
    for _ in range(BISECTION_STEPS):
        mid = (low + high) / 2.0
        if high - low <= RATE_TOLERANCE:
            return mid
        mid_value = _npv(mid, times, amounts)
        if not math.isfinite(mid_value):
            return None
        if mid_value == 0.0:
            return mid
        if (low_value < 0) != (mid_value < 0):
            high = mid
        else:
            low = mid
            low_value = mid_value
    return (low + high) / 2.0


def calculate_xirr(
    cashflows: list[tuple[date | datetime | str, float]],
    guess: float = 0.1,
) -> float | None:
    """Return the annualized money-weighted return in percent, or None if not solvable."""
    if len(cashflows) < 2:
        return None
    if not math.isfinite(guess):
        raise ValueError("guess must be a finite number")

    parsed: list[tuple[date, float]] = []
    for item in cashflows:
        try:
            raw_date, raw_amount = item
        except (TypeError, ValueError) as exc:
            raise ValueError("Each cashflow must be a (date, amount) pair") from exc
        amount = float(raw_amount)
        if not math.isfinite(amount):
            raise ValueError(f"Cashflow amount must be finite: {raw_amount!r}")
        if amount == 0.0:
            continue
        parsed.append((_to_date(raw_date), amount))

    if len(parsed) < 2:
        return None
    if all(amount > 0 for _, amount in parsed) or all(amount < 0 for _, amount in parsed):
        return None

    parsed.sort(key=lambda item: item[0])
    first_date = parsed[0][0]
    last_date = parsed[-1][0]
    if first_date == last_date:
        return None

    times = [(flow_date - first_date).days / DAYS_PER_YEAR for flow_date, _ in parsed]
    amounts = [amount for _, amount in parsed]

    rate = _solve_newton(times, amounts, guess)
    if rate is None:
        rate = _solve_bisection(times, amounts)
    if rate is None:
        return None
    return rate * 100.0


def _txn_value(txn: dict[str, Any], key: str) -> Any:
    if not isinstance(txn, dict) or key not in txn:
        raise ValueError(f"Transaction is missing field {key!r}")
    return txn[key]


def _sorted_transactions(
    transactions: list[dict[str, Any]],
) -> list[tuple[int, date, str, float, float]]:
    rows: list[tuple[int, date, str, float, float, int]] = []
    for index, txn in enumerate(transactions):
        scheme_code = int(_txn_value(txn, "scheme_code"))
        txn_date = _to_date(_txn_value(txn, "txn_date"))
        txn_type = str(_txn_value(txn, "txn_type")).strip().upper()
        if txn_type not in {"BUY", "SELL"}:
            raise ValueError(f"Unsupported txn_type: {txn_type!r}")
        units = float(_txn_value(txn, "units"))
        amount = float(_txn_value(txn, "amount_inr"))
        if not math.isfinite(units) or units <= 0:
            raise ValueError(f"units must be positive for scheme {scheme_code}: {units!r}")
        if not math.isfinite(amount) or amount < 0:
            raise ValueError(f"amount_inr must be non-negative for scheme {scheme_code}: {amount!r}")
        rows.append((scheme_code, txn_date, txn_type, units, amount, index))

    rows.sort(key=lambda row: (row[1], row[5]))
    return [(code, txn_date, txn_type, units, amount) for code, txn_date, txn_type, units, amount, _ in rows]


def compute_holdings(
    transactions: list[dict[str, Any]],
    latest_navs: dict[int, float],
    scheme_names: dict[int, str] | None = None,
    as_of_date: date | None = None,
) -> list[dict[str, Any]]:
    """Return open holdings valued with average-cost basis and per-scheme XIRR."""
    if not transactions:
        return []
    terminal_date = _to_date(as_of_date) if as_of_date is not None else date.today()
    names = scheme_names or {}

    units_by_scheme: dict[int, float] = {}
    cost_by_scheme: dict[int, float] = {}
    flows_by_scheme: dict[int, list[tuple[date, float]]] = {}

    for scheme_code, txn_date, txn_type, units, amount in _sorted_transactions(transactions):
        held_units = units_by_scheme.get(scheme_code, 0.0)
        held_cost = cost_by_scheme.get(scheme_code, 0.0)
        flows = flows_by_scheme.setdefault(scheme_code, [])

        if txn_type == "BUY":
            units_by_scheme[scheme_code] = held_units + units
            cost_by_scheme[scheme_code] = held_cost + amount
            flows.append((txn_date, -amount))
        else:
            if units > held_units + 1e-9:
                raise ValueError(
                    f"SELL of {units} units exceeds available {held_units} units "
                    f"for scheme {scheme_code} on {txn_date.isoformat()}"
                )
            average_cost = held_cost / held_units if held_units > 0 else 0.0
            if units >= held_units - 1e-9:
                units_by_scheme[scheme_code] = 0.0
                cost_by_scheme[scheme_code] = 0.0
            else:
                units_by_scheme[scheme_code] = held_units - units
                cost_by_scheme[scheme_code] = held_cost - average_cost * units
            flows.append((txn_date, amount))

    open_schemes = [code for code, units in units_by_scheme.items() if units > 1e-9]
    if not open_schemes:
        return []

    open_schemes.sort()
    latest_values: dict[int, float] = {}
    for scheme_code in open_schemes:
        if scheme_code not in latest_navs or latest_navs[scheme_code] is None:
            raise ValueError(f"Missing latest NAV for scheme {scheme_code}")
        latest_nav = float(latest_navs[scheme_code])
        if not math.isfinite(latest_nav) or latest_nav <= 0:
            raise ValueError(f"Latest NAV must be positive for scheme {scheme_code}: {latest_nav!r}")
        latest_values[scheme_code] = latest_nav

    values = {
        code: units_by_scheme[code] * latest_values[code] for code in open_schemes
    }
    total_value = math.fsum(values.values())

    holdings: list[dict[str, Any]] = []
    for scheme_code in open_schemes:
        units = units_by_scheme[scheme_code]
        invested = cost_by_scheme[scheme_code]
        latest_nav = latest_values[scheme_code]
        current_value = values[scheme_code]
        gain = current_value - invested
        return_pct = (gain / invested * 100.0) if invested > 1e-9 else None
        allocation_pct = (current_value / total_value * 100.0) if total_value > 0 else 0.0
        flows = [*flows_by_scheme[scheme_code], (terminal_date, current_value)]
        holdings.append(
            {
                "scheme_code": scheme_code,
                "scheme_name": names.get(scheme_code, f"Scheme {scheme_code}"),
                "units": units,
                "avg_cost_nav": invested / units,
                "latest_nav": latest_nav,
                "invested_inr": invested,
                "current_value_inr": current_value,
                "unrealized_gain_inr": gain,
                "unrealized_return_pct": return_pct,
                "allocation_pct": allocation_pct,
                "xirr_pct": calculate_xirr(flows),
            }
        )
    return holdings


def compute_portfolio_summary(
    transactions: list[dict[str, Any]],
    latest_navs: dict[int, float],
    scheme_names: dict[int, str] | None = None,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Return portfolio totals plus the holdings list."""
    terminal_date = _to_date(as_of_date) if as_of_date is not None else date.today()
    holdings = compute_holdings(transactions, latest_navs, scheme_names, terminal_date)

    if not transactions:
        return {
            "total_invested_inr": 0.0,
            "total_current_value_inr": 0.0,
            "total_gain_inr": 0.0,
            "absolute_return_pct": None,
            "portfolio_xirr_pct": None,
            "as_of_date": terminal_date.isoformat(),
            "holdings": [],
        }

    total_invested = math.fsum(item["invested_inr"] for item in holdings)
    total_current = math.fsum(item["current_value_inr"] for item in holdings)
    total_gain = total_current - total_invested
    absolute_return_pct = (total_gain / total_invested * 100.0) if total_invested > 1e-9 else None

    portfolio_flows: list[tuple[date, float]] = []
    for _scheme_code, txn_date, txn_type, _units, amount in _sorted_transactions(transactions):
        portfolio_flows.append((txn_date, -amount if txn_type == "BUY" else amount))
    if total_current > 0:
        portfolio_flows.append((terminal_date, total_current))
    portfolio_xirr_pct = calculate_xirr(portfolio_flows)

    return {
        "total_invested_inr": total_invested,
        "total_current_value_inr": total_current,
        "total_gain_inr": total_gain,
        "absolute_return_pct": absolute_return_pct,
        "portfolio_xirr_pct": portfolio_xirr_pct,
        "as_of_date": terminal_date.isoformat(),
        "holdings": holdings,
    }


def _format_inr(value: float) -> str:
    return f"{value:,.2f}"


def _format_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def _print_summary(summary: dict[str, Any], title: str) -> None:
    print(title)
    print(f"  As of date:          {summary['as_of_date']}")
    print(f"  Total invested:      INR {_format_inr(summary['total_invested_inr'])}")
    print(f"  Current value:       INR {_format_inr(summary['total_current_value_inr'])}")
    print(f"  Total gain:          INR {_format_inr(summary['total_gain_inr'])}")
    print(f"  Absolute return:     {_format_pct(summary['absolute_return_pct'])}")
    print(f"  Portfolio XIRR:      {_format_pct(summary['portfolio_xirr_pct'])}")
    holdings = summary["holdings"]
    if not holdings:
        print("  Holdings:            none")
        return
    print("  Holdings:")
    for item in holdings:
        print(
            f"    {item['scheme_code']} {item['scheme_name']}: "
            f"units={item['units']:.4f}, avg_cost_nav={item['avg_cost_nav']:.4f}, "
            f"latest_nav={item['latest_nav']:.4f}, "
            f"invested=INR {_format_inr(item['invested_inr'])}, "
            f"value=INR {_format_inr(item['current_value_inr'])}, "
            f"gain=INR {_format_inr(item['unrealized_gain_inr'])}, "
            f"return={_format_pct(item['unrealized_return_pct'])}, "
            f"allocation={_format_pct(item['allocation_pct'])}, "
            f"xirr={_format_pct(item['xirr_pct'])}"
        )


def _load_db_data(conn: Any) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, float]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT scheme_code, txn_date, txn_type, units, nav_at_txn, amount_inr
            FROM transactions
            ORDER BY txn_date ASC, id ASC
            """
        )
        transactions = [
            {
                "scheme_code": int(row[0]),
                "txn_date": row[1],
                "txn_type": row[2],
                "units": float(row[3]),
                "nav_at_txn": float(row[4]),
                "amount_inr": float(row[5]),
            }
            for row in cur.fetchall()
        ]
        cur.execute("SELECT scheme_code, scheme_name FROM schemes")
        scheme_names = {int(row[0]): row[1] for row in cur.fetchall()}
        cur.execute(
            """
            SELECT DISTINCT ON (scheme_code) scheme_code, nav
            FROM nav_history
            ORDER BY scheme_code, nav_date DESC
            """
        )
        latest_navs = {int(row[0]): float(row[1]) for row in cur.fetchall()}
    return transactions, scheme_names, latest_navs


SAMPLE_TRANSACTIONS: list[dict[str, Any]] = [
    {
        "scheme_code": 122639,
        "txn_date": date(2024, 1, 1),
        "txn_type": "BUY",
        "units": 10.0,
        "nav_at_txn": 80.0,
        "amount_inr": 800.0,
    },
    {
        "scheme_code": 122639,
        "txn_date": date(2024, 7, 1),
        "txn_type": "BUY",
        "units": 10.0,
        "nav_at_txn": 90.0,
        "amount_inr": 900.0,
    },
    {
        "scheme_code": 122639,
        "txn_date": date(2025, 1, 1),
        "txn_type": "BUY",
        "units": 10.0,
        "nav_at_txn": 100.0,
        "amount_inr": 1000.0,
    },
]
SAMPLE_LATEST_NAV = 110.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute deterministic NAVLens portfolio metrics from PostgreSQL."
    )
    parser.add_argument(
        "--as-of",
        dest="as_of",
        default=None,
        help="Terminal valuation date in YYYY-MM-DD format (default: today).",
    )
    args = parser.parse_args(argv)
    as_of_date = _to_date(args.as_of) if args.as_of else date.today()

    from src.ingestion.load_to_db import get_db_connection

    conn = get_db_connection()
    try:
        transactions, scheme_names, latest_navs = _load_db_data(conn)
    finally:
        conn.close()

    if not transactions:
        latest_for_sample = {122639: latest_navs.get(122639, SAMPLE_LATEST_NAV)}
        names_for_sample = {122639: scheme_names.get(122639, "Sample Fund")}
        summary = compute_portfolio_summary(
            SAMPLE_TRANSACTIONS, latest_for_sample, names_for_sample, as_of_date
        )
        _print_summary(
            summary,
            "SAMPLE DATA (no transactions in database): 3 mock SIP BUY entries for scheme 122639",
        )
        return 0

    summary = compute_portfolio_summary(transactions, latest_navs, scheme_names, as_of_date)
    _print_summary(summary, "Portfolio summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
