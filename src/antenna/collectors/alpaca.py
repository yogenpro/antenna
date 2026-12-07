"""Alpaca Market Data Corporate Actions client (16 corporate-action categories).

Uses paper-account Market Data API only; never touches trading/order endpoints.
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any

import httpx

ACTIONS_URL = "https://data.alpaca.markets/v1/corporate-actions"


class AlpacaActionsClient:
    """Paginated client for Alpaca's /v1/corporate-actions endpoint."""

    def __init__(
        self,
        api_key_id: str,
        api_secret_key: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._headers = {
            "APCA-API-KEY-ID": api_key_id,
            "APCA-API-SECRET-KEY": api_secret_key,
            "Accept": "application/json",
            "User-Agent": "Antenna/0.1",
        }
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AlpacaActionsClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_actions(
        self,
        start_date: date | str,
        end_date: date | str,
        *,
        symbols: list[str] | None = None,
        types: list[str] | None = None,
        max_pages: int = 100,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch all corporate action events across pages, grouped by Alpaca category."""
        s = start_date.isoformat() if isinstance(start_date, date) else str(start_date)[:10]
        e = end_date.isoformat() if isinstance(end_date, date) else str(end_date)[:10]

        merged: dict[str, list[dict[str, Any]]] = {}
        page_token: str | None = None

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "start": s,
                "end": e,
                "limit": 1000,
                "sort": "asc",
            }
            if symbols:
                params["symbols"] = ",".join(symbols)
            if types:
                params["types"] = ",".join(types)
            if page_token:
                params["page_token"] = page_token

            payload = self._get_with_retry(params)
            ca = payload.get("corporate_actions") or {}
            for category, items in ca.items():
                if items:
                    merged.setdefault(category, []).extend(items)
            page_token = payload.get("next_page_token")
            if not page_token:
                break
        return merged

    def _get_with_retry(self, params: dict[str, Any], retries: int = 4) -> dict[str, Any]:
        for attempt in range(retries):
            try:
                resp = self._client.get(ACTIONS_URL, params=params, headers=self._headers)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(f"Alpaca corporate-actions HTTP {resp.status_code}")
            except httpx.HTTPError:
                if attempt == retries - 1:
                    raise RuntimeError("Alpaca corporate-actions request failed") from None
                time.sleep(1.5 * (2**attempt))
        raise RuntimeError("Alpaca corporate-actions retries exhausted")
