"""Nasdaq Trader daily symbol directory + Nasdaq public dividend cross-verifier.

Both endpoints are completely free and require no API keys:
- https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt
- https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt
- https://api.nasdaq.com/api/quote/{symbol}/dividends?assetclass=etf|stocks
"""

from __future__ import annotations

from datetime import date
from typing import Any

import httpx
import pandas as pd

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

EXCHANGE_MAP = {
    "A": "NYSEMKT",
    "N": "NYSE",
    "P": "NYSEARCA",
    "Z": "BATS",
    "V": "IEXG",
    "Q": "NASDAQ",
}


def normalize_nasdaq_symbol(sym: str) -> str:
    """Convert Nasdaq/CQS symbol notation to Sharadar dot notation (e.g., BRK.B)."""
    s = str(sym or "").strip().upper()
    # CQS uses BRK.B or BRK-B or BRK/B; Nasdaq Trader uses BRK.B in CQS and BRK/B in ACT.
    if "/" in s:
        s = s.replace("/", ".")
    return s


def parse_nasdaq_listed(text: str, observed_date: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lines = text.splitlines()
    if not lines:
        return rows
    header = lines[0].split("|")
    idx = {name.strip(): i for i, name in enumerate(header)}
    for line in lines[1:]:
        if line.startswith("File Creation Time:"):
            break
        parts = line.split("|")
        if len(parts) < 7:
            continue
        test_issue = parts[idx.get("Test Issue", 3)].strip().upper()
        if test_issue == "Y":
            continue
        sym = normalize_nasdaq_symbol(parts[idx.get("Symbol", 0)])
        if not sym:
            continue
        name = parts[idx.get("Security Name", 1)].strip()
        is_etf = parts[idx.get("ETF", 6)].strip().upper() == "Y"
        rows.append(
            {
                "observed_date": observed_date,
                "ticker": sym,
                "name": name,
                "exchange": "NASDAQ",
                "is_etf": is_etf,
                "source_list": "nasdaqlisted",
            }
        )
    return rows


def parse_other_listed(text: str, observed_date: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lines = text.splitlines()
    if not lines:
        return rows
    header = lines[0].split("|")
    idx = {name.strip(): i for i, name in enumerate(header)}
    for line in lines[1:]:
        if line.startswith("File Creation Time:"):
            break
        parts = line.split("|")
        if len(parts) < 7:
            continue
        test_issue = parts[idx.get("Test Issue", 6)].strip().upper()
        if test_issue == "Y":
            continue
        cqs = parts[idx.get("CQS Symbol", 3)].strip()
        act = parts[idx.get("ACT Symbol", 0)].strip()
        sym = normalize_nasdaq_symbol(cqs or act)
        if not sym:
            continue
        name = parts[idx.get("Security Name", 1)].strip()
        ex_code = parts[idx.get("Exchange", 2)].strip().upper()
        exchange = EXCHANGE_MAP.get(ex_code, ex_code or "OTHER")
        is_etf = parts[idx.get("ETF", 4)].strip().upper() == "Y"
        rows.append(
            {
                "observed_date": observed_date,
                "ticker": sym,
                "name": name,
                "exchange": exchange,
                "is_etf": is_etf,
                "source_list": "otherlisted",
            }
        )
    return rows


class NasdaqClient:
    """Free Nasdaq Trader directory and Nasdaq public dividend verifier."""

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Accept": "application/json, text/plain, */*",
        }
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        )
        self._div_consecutive_errors = 0
        self._div_circuit_open = False

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> NasdaqClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_symbol_directory(self, observed_date: date | None = None) -> pd.DataFrame:
        obs = observed_date or date.today()
        r1 = self._client.get(NASDAQ_LISTED_URL, headers=self._headers)
        r1.raise_for_status()
        r2 = self._client.get(OTHER_LISTED_URL, headers=self._headers)
        r2.raise_for_status()
        records = parse_nasdaq_listed(r1.text, obs) + parse_other_listed(r2.text, obs)
        df = pd.DataFrame(records)
        if df.empty:
            return pd.DataFrame(
                columns=["observed_date", "ticker", "name", "exchange", "is_etf", "source_list"]
            )
        return df.drop_duplicates("ticker", keep="first").sort_values("ticker").reset_index(drop=True)

    def fetch_dividends(self, ticker: str, *, is_etf: bool = True) -> dict[str, float]:
        """Best-effort cross-check of cash dividends via Nasdaq public quote API.

        Uses a short 5s timeout and trips an in-session circuit breaker after 2 consecutive
        transport/timeout failures (e.g. Akamai bot tarpit) so sync never stalls.

        Always returns ``{ISO ex-date: summed cash amount}``; any non-200 response or any
        unexpected/undecodable payload shape degrades to an empty mapping instead of raising.
        """
        if self._div_circuit_open:
            return {}
        sym = ticker.strip().upper().replace(".", "-")
        asset_class = "etf" if is_etf else "stocks"
        url = f"https://api.nasdaq.com/api/quote/{sym}/dividends?assetclass={asset_class}"
        try:
            resp = self._client.get(url, headers=self._headers, timeout=5.0)
            if resp.status_code == 200:
                self._div_consecutive_errors = 0
                payload = resp.json()
                return _parse_nasdaq_div_payload(payload)
            if resp.status_code in (403, 429, 500, 502, 503, 504):
                self._div_consecutive_errors += 1
                if self._div_consecutive_errors >= 2:
                    self._div_circuit_open = True
            return {}
        except (httpx.HTTPError, ValueError, TypeError):
            self._div_consecutive_errors += 1
            if self._div_consecutive_errors >= 2:
                self._div_circuit_open = True
            return {}


def _nasdaq_mapping(value: Any) -> dict[str, Any]:
    """Narrow an untrusted JSON value to a mapping, else an empty mapping."""
    return value if isinstance(value, dict) else {}


def _parse_nasdaq_div_payload(payload: Any) -> dict[str, float]:
    """Parse api.nasdaq.com dividend JSON into ``{ISO ex-date: summed cash amount}``.

    The public quote endpoint is inconsistent for symbols without dividend history and may
    answer with ``{"data": "N/A"}``, ``{"data": {"dividends": []}}``,
    ``{"data": {"dividends": {"rows": "N/A"}}}``, a bare list, or plain ``null``.
    Every level is therefore type-checked so malformed payloads degrade to ``{}`` (never raise).
    """
    data = _nasdaq_mapping(_nasdaq_mapping(payload).get("data"))
    raw_rows = _nasdaq_mapping(data.get("dividends")).get("rows")
    if isinstance(raw_rows, dict):
        raw_rows = [raw_rows]
    if not isinstance(raw_rows, list):
        return {}
    out: dict[str, float] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        ex_s = row.get("exOrEffDate") or ""
        amt_s = str(row.get("amount") or "").replace("$", "").strip()
        if not ex_s or ex_s == "N/A" or not amt_s or amt_s == "N/A":
            continue
        try:
            dt = pd.to_datetime(ex_s).strftime("%Y-%m-%d")
            amt = float(amt_s)
        except (ValueError, TypeError):
            continue
        if amt > 0:
            out[dt] = out.get(dt, 0.0) + amt
    return out