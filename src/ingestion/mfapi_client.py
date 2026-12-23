"""Client for api.mfapi.in: fetches and validates scheme metadata and NAV history."""

from __future__ import annotations

import logging
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

DATE_FMT = "%d-%m-%Y"


class SchemeMeta(BaseModel):
    scheme_code: int
    scheme_name: str
    fund_house: str | None = None
    scheme_type: str | None = None
    scheme_category: str | None = None
    isin_growth: str | None = None
    isin_div_reinvestment: str | None = None


class NavRecord(BaseModel):
    scheme_code: int
    nav_date: date
    nav: Decimal = Field(gt=0)
    source: str = "mfapi"

    @field_validator("nav_date", mode="before")
    @classmethod
    def parse_nav_date(cls, value: Any) -> Any:
        # mfapi.in returns dates as DD-MM-YYYY strings.
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, str):
            return datetime.strptime(value.strip(), DATE_FMT).date()
        raise ValueError("nav_date must be a DD-MM-YYYY string or date")

    @field_validator("nav", mode="before")
    @classmethod
    def parse_nav(cls, value: Any) -> Any:
        if isinstance(value, Decimal):
            decimal_value = value
        elif isinstance(value, bool) or value is None:
            raise ValueError("nav must be numeric")
        else:
            text = str(value).strip()
            if not text:
                raise ValueError("nav must be numeric")
            try:
                decimal_value = Decimal(text)
            except InvalidOperation as exc:
                raise ValueError(f"nav is not numeric: {value!r}") from exc
        if not decimal_value.is_finite():
            raise ValueError(f"nav is not finite: {value!r}")
        return decimal_value


class SchemePayload(BaseModel):
    scheme: SchemeMeta
    nav_history: list[NavRecord] = Field(default_factory=list)
    rejected_count: int = 0


class MFApiClient:
    def __init__(
        self,
        base_url: str = "https://api.mfapi.in/mf",
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _get_json(self, url: str) -> dict[str, Any]:
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Unexpected response from {url}: not a JSON object")  # noqa: TRY004
        return payload

    def _parse_payload(self, payload: dict[str, Any], scheme_code: int) -> SchemePayload:
        meta_raw = {
            "scheme_code": payload.get("meta", {}).get("scheme_code", scheme_code)
            if isinstance(payload.get("meta"), dict)
            else scheme_code,
            "scheme_name": payload.get("meta", {}).get("scheme_name")
            if isinstance(payload.get("meta"), dict)
            else None,
            "fund_house": payload.get("meta", {}).get("fund_house")
            if isinstance(payload.get("meta"), dict)
            else None,
            "scheme_type": payload.get("meta", {}).get("scheme_type")
            if isinstance(payload.get("meta"), dict)
            else None,
            "scheme_category": payload.get("meta", {}).get("scheme_category")
            if isinstance(payload.get("meta"), dict)
            else None,
            "isin_growth": payload.get("meta", {}).get("isin_growth")
            if isinstance(payload.get("meta"), dict)
            else None,
            "isin_div_reinvestment": payload.get("meta", {}).get("isin_div_reinvestment")
            if isinstance(payload.get("meta"), dict)
            else None,
        }
        scheme = SchemeMeta.model_validate(meta_raw)

        rows = payload.get("data") or []
        if not isinstance(rows, list):
            raise ValueError(f"Unexpected 'data' field for scheme {scheme_code}: not a list")  # noqa: TRY004

        nav_history: list[NavRecord] = []
        rejected = 0
        for row in rows:
            if not isinstance(row, dict):
                rejected += 1
                logger.warning("Scheme %s: rejected non-object row %r", scheme_code, row)
                continue
            candidate = {
                "scheme_code": scheme_code,
                "nav_date": row.get("date"),
                "nav": row.get("nav"),
                "source": "mfapi",
            }
            try:
                nav_history.append(NavRecord.model_validate(candidate))
            except (ValidationError, ValueError) as exc:
                rejected += 1
                logger.warning(
                    "Scheme %s: rejected row date=%r nav=%r (%s)",
                    scheme_code,
                    row.get("date"),
                    row.get("nav"),
                    exc,
                )

        return SchemePayload(scheme=scheme, nav_history=nav_history, rejected_count=rejected)

    def fetch_scheme_history(self, scheme_code: int) -> SchemePayload:
        url = f"{self.base_url}/{scheme_code}"
        payload = self._get_json(url)
        return self._parse_payload(payload, scheme_code)

    def fetch_latest_nav(self, scheme_code: int) -> SchemePayload:
        url = f"{self.base_url}/{scheme_code}/latest"
        payload = self._get_json(url)
        return self._parse_payload(payload, scheme_code)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    client = MFApiClient()
    result = client.fetch_scheme_history(122639)
    print(f"Scheme: {result.scheme.scheme_name}")
    print(f"Valid rows: {len(result.nav_history)}")
    print(f"Rejected rows: {result.rejected_count}")
    latest = max(result.nav_history, key=lambda record: record.nav_date, default=None)
    print(f"Latest NAV: {latest}")
