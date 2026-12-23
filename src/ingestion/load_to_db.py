"""Load validated SchemePayload objects into PostgreSQL (idempotent upserts)."""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import execute_values

from src.ingestion.mfapi_client import MFApiClient, NavRecord, SchemeMeta, SchemePayload

logger = logging.getLogger(__name__)

UPSERT_SCHEME_SQL = """
INSERT INTO schemes (
    scheme_code,
    scheme_name,
    fund_house,
    scheme_type,
    scheme_category,
    isin_growth,
    isin_div_reinvestment,
    updated_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
ON CONFLICT (scheme_code) DO UPDATE SET
    scheme_name = EXCLUDED.scheme_name,
    fund_house = EXCLUDED.fund_house,
    scheme_type = EXCLUDED.scheme_type,
    scheme_category = EXCLUDED.scheme_category,
    isin_growth = EXCLUDED.isin_growth,
    isin_div_reinvestment = EXCLUDED.isin_div_reinvestment,
    updated_at = NOW()
"""

UPSERT_NAV_HISTORY_SQL = """
INSERT INTO nav_history (scheme_code, nav_date, nav, source)
VALUES %s
ON CONFLICT (scheme_code, nav_date) DO UPDATE SET
    nav = EXCLUDED.nav,
    source = EXCLUDED.source,
    ingested_at = NOW()
"""


def get_db_connection() -> Any:
    """Open a PostgreSQL connection from .env settings."""
    load_dotenv()
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "mf_intelligence"),
        user=os.getenv("POSTGRES_USER", "mf_admin"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def upsert_scheme(conn: Any, scheme: SchemeMeta) -> None:
    """Insert or refresh one scheme row."""
    with conn.cursor() as cur:
        cur.execute(
            UPSERT_SCHEME_SQL,
            (
                scheme.scheme_code,
                scheme.scheme_name,
                scheme.fund_house,
                scheme.scheme_type,
                scheme.scheme_category,
                scheme.isin_growth,
                scheme.isin_div_reinvestment,
            ),
        )


def upsert_nav_history(conn: Any, records: list[NavRecord], batch_size: int = 1000) -> int:
    """Bulk upsert NAV rows in batches. Returns the number of rows processed."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not records:
        return 0

    rows = [(r.scheme_code, r.nav_date, r.nav, r.source) for r in records]
    processed = 0
    with conn.cursor() as cur:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            execute_values(cur, UPSERT_NAV_HISTORY_SQL, batch, page_size=batch_size)
            processed += len(batch)
    return processed


def load_scheme_payload(payload: SchemePayload, conn: Any | None = None) -> tuple[int, int]:
    """Load a scheme and its NAV history in one transaction.

    Returns (rows_loaded, rejected_count). Opens and closes its own connection
    only when `conn` is None.
    """
    owns_conn = conn is None
    active_conn = get_db_connection() if owns_conn else conn
    try:
        upsert_scheme(active_conn, payload.scheme)
        rows_loaded = upsert_nav_history(active_conn, payload.nav_history)
        active_conn.commit()
        return rows_loaded, payload.rejected_count
    except Exception:
        active_conn.rollback()
        raise
    finally:
        if owns_conn:
            active_conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch mutual fund schemes from mfapi.in and load them into PostgreSQL."
    )
    parser.add_argument(
        "scheme_codes",
        nargs="*",
        type=int,
        default=None,
        help="Scheme codes to load (default: 122639).",
    )
    args = parser.parse_args(argv)
    scheme_codes = args.scheme_codes or [122639]

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    client = MFApiClient()
    total_loaded = 0
    total_rejected = 0
    failures = 0

    for code in scheme_codes:
        try:
            payload = client.fetch_scheme_history(code)
            loaded, rejected = load_scheme_payload(payload)
        except Exception as exc:  # noqa: BLE001 - report per scheme and continue
            failures += 1
            logger.error("Scheme %s failed: %s", code, exc)
            continue
        total_loaded += loaded
        total_rejected += rejected
        print(
            f"Scheme {code} ({payload.scheme.scheme_name}): "
            f"loaded {loaded} rows, skipped {rejected} rejected rows"
        )

    print(f"Summary: loaded {total_loaded} rows, skipped {total_rejected} rejected rows")
    if failures:
        print(f"Failed schemes: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
