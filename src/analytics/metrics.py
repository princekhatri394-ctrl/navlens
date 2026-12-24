"""Deterministic performance and risk metrics for mutual fund NAV history."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import pandas as pd

DAYS_PER_YEAR = 365.25
TRAILING_PERIODS: tuple[str, ...] = ("1M", "3M", "6M", "1Y", "3Y", "5Y", "MAX")


def _period_offset(period: str) -> pd.DateOffset:
    offsets: dict[str, pd.DateOffset] = {
        "1M": pd.DateOffset(months=1),
        "3M": pd.DateOffset(months=3),
        "6M": pd.DateOffset(months=6),
        "1Y": pd.DateOffset(years=1),
        "3Y": pd.DateOffset(years=3),
        "5Y": pd.DateOffset(years=5),
    }
    if period not in offsets:
        raise ValueError(f"Unsupported period: {period!r}. Use one of {TRAILING_PERIODS}.")
    return offsets[period]


def _extract_fields(record: Any) -> tuple[Any, Any]:
    if isinstance(record, Mapping):
        if "nav_date" not in record or "nav" not in record:
            raise ValueError("Each record must contain 'nav_date' and 'nav'")
        return record["nav_date"], record["nav"]
    if not hasattr(record, "nav_date") or not hasattr(record, "nav"):
        raise ValueError("Each record must have 'nav_date' and 'nav' attributes")
    return record.nav_date, record.nav


def _to_timestamp(value: Any) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return value.normalize()
    if isinstance(value, datetime):
        return pd.Timestamp(value.date())
    if isinstance(value, date):
        return pd.Timestamp(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return pd.Timestamp(datetime.strptime(text, "%d-%m-%Y"))
        except ValueError:
            pass
        try:
            return pd.Timestamp(text).normalize()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid nav_date: {value!r}") from exc
    raise ValueError(f"Invalid nav_date: {value!r}")


def to_nav_dataframe(records: list[dict[str, Any]] | list[Any]) -> pd.DataFrame:
    """Convert NAV records (dicts or NavRecord-like objects) into a sorted DataFrame."""
    if not records:
        raise ValueError("records must not be empty")

    dates: list[pd.Timestamp] = []
    navs: list[float] = []
    for record in records:
        raw_date, raw_nav = _extract_fields(record)
        dates.append(_to_timestamp(raw_date))
        if isinstance(raw_nav, bool):
            raise ValueError(f"Invalid nav value: {raw_nav!r}")  # noqa: TRY004
        try:
            nav_value = float(raw_nav)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid nav value: {raw_nav!r}") from exc
        if not math.isfinite(nav_value) or nav_value <= 0:
            raise ValueError(f"NAV must be a positive finite number: {raw_nav!r}")
        navs.append(nav_value)

    df = pd.DataFrame({"nav_date": pd.to_datetime(dates), "nav": navs})
    df["nav"] = df["nav"].astype(float)
    df = df.sort_values("nav_date", kind="mergesort")
    df = df.drop_duplicates(subset="nav_date", keep="last", ignore_index=True)
    return df


def _sorted_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, date-sorted copy with only nav_date and nav columns."""
    if df is None or df.empty:
        return pd.DataFrame(
            {
                "nav_date": pd.Series(dtype="datetime64[ns]"),
                "nav": pd.Series(dtype="float64"),
            }
        )
    missing = {"nav_date", "nav"} - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing columns: {sorted(missing)}")
    frame = df[["nav_date", "nav"]].copy()
    frame["nav_date"] = pd.to_datetime(frame["nav_date"])
    frame["nav"] = frame["nav"].astype(float)
    frame = frame.sort_values("nav_date", kind="mergesort", ignore_index=True)
    return frame


def calculate_trailing_return(df: pd.DataFrame, period: str) -> float | None:
    """Return the percentage return over a trailing period, or None if history is short."""
    frame = _sorted_frame(df)
    if len(frame) < 2:
        return None

    end_nav = float(frame["nav"].iloc[-1])
    if period == "MAX":
        start_nav = float(frame["nav"].iloc[0])
    else:
        target = frame["nav_date"].iloc[-1] - _period_offset(period)
        eligible = frame[frame["nav_date"] <= target]
        if eligible.empty:
            return None
        start_nav = float(eligible["nav"].iloc[-1])

    if start_nav <= 0:
        return None
    return (end_nav / start_nav - 1.0) * 100.0


def calculate_cagr(df: pd.DataFrame, years: float | None = None) -> float | None:
    """Return the annualized percentage return, or None if history is too short."""
    frame = _sorted_frame(df)
    if len(frame) < 2:
        return None
    if years is not None:
        if not math.isfinite(years) or years <= 0:
            raise ValueError("years must be a positive number")
        whole_years = int(years)
        extra_days = (years - whole_years) * DAYS_PER_YEAR
        target = frame["nav_date"].iloc[-1] - pd.DateOffset(years=whole_years)
        if extra_days > 0:
            target = target - pd.Timedelta(days=extra_days)
        eligible = frame[frame["nav_date"] <= target]
        if eligible.empty:
            return None
        start_row = eligible.iloc[-1]
    else:
        start_row = frame.iloc[0]

    end_row = frame.iloc[-1]
    start_nav = float(start_row["nav"])
    end_nav = float(end_row["nav"])
    elapsed_years = (end_row["nav_date"] - start_row["nav_date"]).days / DAYS_PER_YEAR
    if elapsed_years <= 0 or start_nav <= 0:
        return None
    return ((end_nav / start_nav) ** (1.0 / elapsed_years) - 1.0) * 100.0


def calculate_volatility(df: pd.DataFrame, trading_days: int = 252) -> float | None:
    """Return annualized volatility in percent, or None if fewer than 2 returns exist."""
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")
    frame = _sorted_frame(df)
    returns = frame["nav"].pct_change().dropna()
    if len(returns) < 2:
        return None
    daily_std = float(returns.std())
    if math.isnan(daily_std):
        return None
    return daily_std * math.sqrt(trading_days) * 100.0


def calculate_max_drawdown(df: pd.DataFrame) -> float | None:
    """Return the most negative peak-to-trough drawdown in percent, or None if empty."""
    frame = _sorted_frame(df)
    if frame.empty:
        return None
    peak = frame["nav"].cummax()
    drawdown = (frame["nav"] / peak - 1.0) * 100.0
    return float(drawdown.min())


def compute_fund_metrics(records: list[dict[str, Any]] | list[Any]) -> dict[str, Any]:
    """Return a summary dict of trailing returns, CAGR, volatility, and max drawdown."""
    df = to_nav_dataframe(records)
    return {
        "start_date": df["nav_date"].iloc[0].date().isoformat(),
        "end_date": df["nav_date"].iloc[-1].date().isoformat(),
        "latest_nav": float(df["nav"].iloc[-1]),
        "trailing_returns": {
            period: calculate_trailing_return(df, period) for period in TRAILING_PERIODS
        },
        "cagr_1y": calculate_cagr(df, 1.0),
        "cagr_3y": calculate_cagr(df, 3.0),
        "cagr_5y": calculate_cagr(df, 5.0),
        "cagr_max": calculate_cagr(df),
        "volatility_pct": calculate_volatility(df),
        "max_drawdown_pct": calculate_max_drawdown(df),
    }


def _format_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def _fetch_nav_records(conn: Any, scheme_code: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT nav_date, nav FROM nav_history WHERE scheme_code = %s ORDER BY nav_date ASC",
            (scheme_code,),
        )
        rows = cur.fetchall()
    return [{"nav_date": row[0], "nav": row[1]} for row in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute deterministic NAVLens metrics for a scheme from PostgreSQL."
    )
    parser.add_argument(
        "scheme_code",
        nargs="?",
        type=int,
        default=122639,
        help="Scheme code to analyse (default: 122639).",
    )
    args = parser.parse_args(argv)

    from src.ingestion.load_to_db import get_db_connection

    conn = get_db_connection()
    try:
        records = _fetch_nav_records(conn, args.scheme_code)
    finally:
        conn.close()

    try:
        metrics = compute_fund_metrics(records)
    except ValueError as exc:
        print(f"Scheme {args.scheme_code}: cannot compute metrics ({exc})")
        return 1

    trailing = metrics["trailing_returns"]
    print(f"Scheme {args.scheme_code} metrics")
    print(f"  Start date:       {metrics['start_date']}")
    print(f"  End date:         {metrics['end_date']}")
    print(f"  Latest NAV:       {metrics['latest_nav']:.4f}")
    print("  Trailing returns:")
    for period in TRAILING_PERIODS:
        print(f"    {period:<4} {_format_pct(trailing[period])}")
    print(f"  CAGR 1Y:          {_format_pct(metrics['cagr_1y'])}")
    print(f"  CAGR 3Y:          {_format_pct(metrics['cagr_3y'])}")
    print(f"  CAGR 5Y:          {_format_pct(metrics['cagr_5y'])}")
    print(f"  CAGR MAX:         {_format_pct(metrics['cagr_max'])}")
    print(f"  Volatility:       {_format_pct(metrics['volatility_pct'])}")
    print(f"  Max drawdown:     {_format_pct(metrics['max_drawdown_pct'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
