"""Massive (formerly Polygon.io) Stocks Basic REST client.

Uses header-only Bearer authentication (never puts the API key in URLs) and enforces
a strict rate limiter (default 4.5 req/min to stay safely inside the 5 req/min free cap).
"""

from __future__ import annotations

import re
import time
from datetime import date
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

import httpx
import pandas as pd

BASE_URL = "https://api.massive.com"
ALLOWED_HOSTS = frozenset({"api.massive.com", "api.polygon.io"})

_MASSIVE_PREF_RE = re.compile(r"^([A-Z0-9]+)p([A-Z0-9]+)$")
_SHARADAR_PREF_RE = re.compile(r"^([A-Z0-9]+)-P([A-Z0-9]+)$")
_DOT_PREF_RE = re.compile(r"^([A-Z0-9]+)\.P([A-Z0-9]+)$")


def normalize_sharadar_ticker(raw: str) -> str:
    """Normalize Massive/Alpaca/exchange ticker notation to exact Sharadar conventions.

    - Massive preferreds: `ABRpD` -> `ABR-PD`, `BACpB` -> `BAC-PB`
    - Alpaca/CQS preferreds: `ABR.PD` or `ABR-PD` -> `ABR-PD`
    - Share classes: `BRK-B` or `BRK/B` -> `BRK.B`
    """
    s = str(raw or "").strip()
    if not s:
        return ""
    # Check case-sensitive Massive preferred suffix BEFORE uppercasing (`ABRpD` -> `ABR-PD`)
    m = _MASSIVE_PREF_RE.match(s)
    if m:
        return f"{m.group(1)}-P{m.group(2)}".upper()
    up = s.upper().replace("/", ".")
    # Preserve Sharadar preferred format `ROOT-P<series>`
    if _SHARADAR_PREF_RE.match(up):
        return up
    m_dot = _DOT_PREF_RE.match(up)
    if m_dot:
        return f"{m_dot.group(1)}-P{m_dot.group(2)}"
    # Otherwise convert Yahoo/Alpaca class hyphen (`BRK-B`, `BF-B`) to Sharadar dot (`BRK.B`)
    if "-" in up and not up.endswith("-"):
        base, suf = up.rsplit("-", 1)
        if len(suf) == 1 and suf.isalpha():
            return f"{base}.{suf}"
    return up


class _TokenRateLimiter:
    def __init__(self, rate_per_min: float) -> None:
        self.min_interval = 60.0 / max(0.5, rate_per_min)
        self._lock = Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self._last)
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


class MassiveClient:
    """Bounded, retry-safe Massive/Polygon REST client."""

    def __init__(
        self,
        api_key: str,
        *,
        rate_per_min: float = 4.5,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "Antenna/0.1",
        }
        self._limiter = _TokenRateLimiter(rate_per_min)
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> MassiveClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        retries: int = 4,
    ) -> dict[str, Any]:
        host = (urlsplit(url).hostname or "").lower()
        if host not in ALLOWED_HOSTS:
            raise ValueError(f"Refusing unexpected Massive host: {host}")

        for attempt in range(retries):
            self._limiter.wait()
            try:
                resp = self._client.get(url, params=params, headers=self._headers)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 15.0 * (attempt + 1)))
                    time.sleep(min(retry_after, 65.0))
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(2.0 * (2**attempt))
                    continue
                raise RuntimeError(f"Massive HTTP {resp.status_code} on {urlsplit(url).path}")
            except httpx.HTTPError:
                if attempt == retries - 1:
                    raise RuntimeError(f"Massive request failed on {urlsplit(url).path}") from None
                time.sleep(2.0 * (2**attempt))
        raise RuntimeError(f"Massive retries exhausted on {urlsplit(url).path}")

    def _paginate(
        self,
        path: str,
        params: dict[str, Any],
        *,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        url = f"{BASE_URL}{path}"
        cur_params: dict[str, Any] | None = dict(params)
        results: list[dict[str, Any]] = []
        for _ in range(max_pages):
            payload = self._get_json(url, params=cur_params)
            batch = payload.get("results") or []
            results.extend(batch)
            next_url = payload.get("next_url")
            if not next_url:
                break
            url = next_url
            cur_params = None
        return results

    def fetch_grouped_bars(
        self,
        trading_date: date | str,
        *,
        adjusted: bool = False,
        include_otc: bool = False,
    ) -> pd.DataFrame:
        """Fetch raw SIP-consolidated OHLCV for all US stocks/ETFs on one session (1 API call)."""
        day_s = trading_date.isoformat() if isinstance(trading_date, date) else str(trading_date)[:10]
        payload = self._get_json(
            f"{BASE_URL}/v2/aggs/grouped/locale/us/market/stocks/{day_s}",
            params={
                "adjusted": "true" if adjusted else "false",
                "include_otc": "true" if include_otc else "false",
            },
        )
        rows = payload.get("results") or []
        if not rows:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "date",
                    "open_unadj",
                    "high_unadj",
                    "low_unadj",
                    "close_unadj",
                    "volume_unadj",
                    "vwap_unadj",
                    "transactions",
                ]
            )
        records = []
        d_val = date.fromisoformat(day_s)
        for r in rows:
            t = normalize_sharadar_ticker(r.get("T", ""))
            c = r.get("c")
            if not t or c is None or float(c) <= 0:
                continue
            o = float(r.get("o") or c)
            h = float(r.get("h") or max(o, float(c)))
            lo = float(r.get("l") or min(o, float(c)))
            v = float(r.get("v") or 0.0)
            vw = float(r["vw"]) if r.get("vw") is not None else float("nan")
            n = int(r["n"]) if r.get("n") is not None else 0
            records.append((t, d_val, o, h, lo, float(c), v, vw, n))
        df = pd.DataFrame(
            records,
            columns=[
                "ticker",
                "date",
                "open_unadj",
                "high_unadj",
                "low_unadj",
                "close_unadj",
                "volume_unadj",
                "vwap_unadj",
                "transactions",
            ],
        )
        return df.drop_duplicates("ticker", keep="last").sort_values("ticker").reset_index(drop=True)

    def fetch_splits(
        self, start_date: date | str, end_date: date | str | None = None
    ) -> list[dict[str, Any]]:
        s = start_date.isoformat() if isinstance(start_date, date) else str(start_date)[:10]
        params: dict[str, Any] = {
            "execution_date.gte": s,
            "limit": 1000,
            "sort": "execution_date",
            "order": "asc",
        }
        if end_date is not None:
            params["execution_date.lte"] = (
                end_date.isoformat() if isinstance(end_date, date) else str(end_date)[:10]
            )
        return self._paginate("/v3/reference/splits", params)

    def fetch_dividends(
        self, start_date: date | str, end_date: date | str | None = None
    ) -> list[dict[str, Any]]:
        s = start_date.isoformat() if isinstance(start_date, date) else str(start_date)[:10]
        params: dict[str, Any] = {
            "ex_dividend_date.gte": s,
            "limit": 1000,
            "sort": "ex_dividend_date",
            "order": "asc",
        }
        if end_date is not None:
            params["ex_dividend_date.lte"] = (
                end_date.isoformat() if isinstance(end_date, date) else str(end_date)[:10]
            )
        return self._paginate("/v3/reference/dividends", params)

    def fetch_tickers(
        self,
        *,
        active: bool = True,
        as_of_date: date | str | None = None,
        max_pages: int = 30,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "market": "stocks",
            "active": "true" if active else "false",
            "limit": 1000,
            "sort": "ticker",
            "order": "asc",
        }
        if as_of_date is not None:
            params["date"] = (
                as_of_date.isoformat() if isinstance(as_of_date, date) else str(as_of_date)[:10]
            )
        return self._paginate("/v3/reference/tickers", params, max_pages=max_pages)
