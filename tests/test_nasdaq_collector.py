"""Offline regression tests for the Nasdaq public dividend cross-verifier (issue #3).

api.nasdaq.com answers with non-object shapes for symbols without dividend history, which
previously crashed ``NasdaqClient.fetch_dividends`` with
``AttributeError: 'list' object has no attribute 'get'``. All checks below run fully offline
via ``httpx.MockTransport`` (no live network, no credentials).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from antenna.collectors.nasdaq import NasdaqClient, _parse_nasdaq_div_payload

# Exact shapes observed in the incident plus adjacent malformed variants.
MALFORMED_PAYLOADS: list[Any] = [
    None,
    {},
    [],
    "N/A",
    {"data": None},
    {"data": "N/A"},
    {"data": {}},
    {"data": []},
    {"data": ["N/A"]},
    {"data": {"dividends": []}},
    {"data": {"dividends": None}},
    {"data": {"dividends": "N/A"}},
    {"data": {"dividends": ["N/A"]}},
    {"data": {"dividends": {"rows": None}}},
    {"data": {"dividends": {"rows": "N/A"}}},
    {"data": {"dividends": {"rows": []}}},
    {"data": {"dividends": {"rows": [None, "N/A", [], 0]}}},
    {"data": {"dividends": {"rows": [{"exOrEffDate": "N/A", "amount": "N/A"}]}}},
    {"data": {"dividends": {"rows": [{"exOrEffDate": None, "amount": None}]}}},
    {"data": {"dividends": {"rows": [{"exOrEffDate": "12/03/2026", "amount": "N/A"}]}}},
    {"data": {"dividends": {"rows": [{"exOrEffDate": "not-a-date", "amount": "1.00"}]}}},
]


def _client_returning(payload: Any) -> NasdaqClient:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return NasdaqClient(transport=httpx.MockTransport(handler), timeout=5.0)


@pytest.mark.parametrize("payload", MALFORMED_PAYLOADS)
def test_parse_nasdaq_div_payload_tolerates_non_object_shapes(payload: Any) -> None:
    """Non-dict data/dividends/rows levels must degrade to {} instead of raising."""
    assert _parse_nasdaq_div_payload(payload) == {}


def test_parse_nasdaq_div_payload_reads_rows() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    {"exOrEffDate": "12/03/2026", "amount": "$4.00"},
                    {"exOrEffDate": "09/24/2026", "amount": "$0.50"},
                    {"exOrEffDate": "N/A", "amount": "N/A"},
                ]
            }
        }
    }
    assert _parse_nasdaq_div_payload(payload) == {
        "2026-12-03": 4.0,
        "2026-09-24": 0.5,
    }


def test_parse_nasdaq_div_payload_sums_same_ex_date() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    {"exOrEffDate": "12/03/2026", "amount": "1.25"},
                    {"exOrEffDate": "12/03/2026", "amount": "0.75"},
                ]
            }
        }
    }
    assert _parse_nasdaq_div_payload(payload) == {"2026-12-03": 2.0}


def test_parse_nasdaq_div_payload_accepts_single_object_row() -> None:
    payload = {
        "data": {"dividends": {"rows": {"exOrEffDate": "12/03/2026", "amount": "1.00"}}}
    }
    assert _parse_nasdaq_div_payload(payload) == {"2026-12-03": 1.0}


@pytest.mark.parametrize("payload", MALFORMED_PAYLOADS)
def test_fetch_dividends_returns_empty_for_malformed_payload(payload: Any) -> None:
    """Regression for issue #3: symbol-without-dividend-history must not crash the collector."""
    client = _client_returning(payload)
    try:
        assert client.fetch_dividends("PDBC", is_etf=True) == {}
        # A malformed-but-200 payload is a data shape, not a transport failure.
        assert client._div_circuit_open is False
        assert client._div_consecutive_errors == 0
    finally:
        client.close()


def test_fetch_dividends_parses_valid_response_offline() -> None:
    payload = {
        "data": {
            "symbol": "PDBC",
            "dividends": {
                "rows": [{"exOrEffDate": "12/03/2026", "amount": "$4.00"}],
            },
        }
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload)

    client = NasdaqClient(transport=httpx.MockTransport(handler), timeout=5.0)
    try:
        assert client.fetch_dividends("pdbc", is_etf=True) == {"2026-12-03": 4.0}
    finally:
        client.close()

    assert len(requests) == 1
    url = str(requests[0].url)
    assert url == "https://api.nasdaq.com/api/quote/PDBC/dividends?assetclass=etf"
