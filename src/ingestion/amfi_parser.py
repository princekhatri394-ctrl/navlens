"""Download and parse AMFI's daily bulk NAV file (NAVAll.txt) and load it into PostgreSQL."""

from __future__ import annotations

import logging
from datetime import date

import requests
from pydantic import ValidationError

from src.ingestion.load_to_db import get_db_connection, upsert_nav_history
from src.ingestion.mfapi_client import NavRecord

logger = logging.getLogger(__name__)

AMFI_NAV_ALL_URL = "https://www.amfiindia.com/spages/NAVAll.txt"

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

# Column positions in the two AMFI layouts:
#   8-column: scheme_code;isin_growth;isin_div;name;plan;option;nav;date
#   6-column: scheme_code;isin_growth;isin_div;name;nav;date
_FIELD_LAYOUTS: dict[int, tuple[int, int]] = {
    8: (6, 7),
    6: (4, 5),
}


def download_daily_file(url: str = AMFI_NAV_ALL_URL, timeout: float = 30.0) -> str:
    """Fetch the raw NAVAll.txt text feed."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def _parse_amfi_date(text: str) -> date:
    """Parse DD-Mon-YYYY (e.g. 23-Dec-2026) or DD-MM-YYYY into a date."""
    parts = text.strip().split("-")
    if len(parts) != 3:
        raise ValueError(f"unrecognised date format: {text!r}")
    day_text, month_text, year_text = (part.strip() for part in parts)
    try:
        day = int(day_text)
        year = int(year_text)
    except ValueError as exc:
        raise ValueError(f"unrecognised date format: {text!r}") from exc
    month_key = month_text.lower()
    if month_key in _MONTHS:
        month = _MONTHS[month_key]
    elif month_key.isdigit():
        month = int(month_key)
    else:
        raise ValueError(f"unrecognised month in date: {text!r}")
    return date(year, month, day)


def parse_rows(
    raw_text: str,
    valid_scheme_codes: set[int] | None = None,
) -> tuple[list[NavRecord], int]:
    """Parse NAVAll.txt text into NavRecords. Returns (valid_records, rejected_count)."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a str")
    if valid_scheme_codes is not None and not isinstance(valid_scheme_codes, set):
        raise TypeError("valid_scheme_codes must be a set of ints or None")

    records: list[NavRecord] = []
    rejected = 0

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if ";" not in line:
            # Category and fund-house header lines have no delimiter.
            continue

        parts = [part.strip() for part in line.split(";")]
        if parts[0].lower() == "scheme code":
            # Column header row.
            continue
        if not parts[0].isdigit():
            # Any other non-data header or footer line.
            continue

        scheme_code = int(parts[0])
        if valid_scheme_codes is not None and scheme_code not in valid_scheme_codes:
            continue

        layout = _FIELD_LAYOUTS.get(len(parts))
        if layout is None:
            rejected += 1
            logger.warning(
                "Line %d: unexpected column count %d for scheme %s",
                line_no,
                len(parts),
                scheme_code,
            )
            continue
        nav_index, date_index = layout

        try:
            nav_date = _parse_amfi_date(parts[date_index])
            record = NavRecord.model_validate(
                {
                    "scheme_code": scheme_code,
                    "nav_date": nav_date,
                    "nav": parts[nav_index],
                    "source": "amfi",
                }
            )
        except (ValidationError, ValueError) as exc:
            rejected += 1
            logger.warning(
                "Line %d: rejected row for scheme %s (nav=%r, date=%r): %s",
                line_no,
                scheme_code,
                parts[nav_index],
                parts[date_index],
                exc,
            )
            continue

        records.append(record)

    return records, rejected


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT scheme_code FROM schemes")
            valid_scheme_codes = {row[0] for row in cur.fetchall()}

        if not valid_scheme_codes:
            print("No schemes found in the schemes table. Run the history backfill first.")
            return 1

        raw_text = download_daily_file()
        records, rejected = parse_rows(raw_text, valid_scheme_codes)
        loaded = upsert_nav_history(conn, records)
        conn.commit()
    except Exception as exc:  # noqa: BLE001 - CLI boundary logs and returns failure
        if conn is not None:
            conn.rollback()
        logger.error("AMFI daily sync failed: %s", exc)
        return 1
    finally:
        if conn is not None:
            conn.close()

    print(
        f"AMFI daily sync: {loaded} rows loaded for "
        f"{len(valid_scheme_codes)} known schemes, {rejected} rows rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
