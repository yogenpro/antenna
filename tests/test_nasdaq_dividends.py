"""Offline regression tests for the Nasdaq public dividend payload parser (incident #7).

``https://api.nasdaq.com/api/quote/{symbol}/dividends`` is undocumented and returns
several non-dict shapes for symbols without dividend history, which previously raised
``AttributeError: 'list' object has no attribute 'get'`` inside
``_parse_nasdaq_div_payload`` and aborted the sync. Everything here runs fully offline
via ``httpx.MockTransport`` -- no live network and no credentials.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from antenna.collectors.nasdaq import NasdaqClient, _parse_nasdaq_div_payload

# Shapes observed from api.nasdaq.com for symbols without dividend history, plus
# adjacent degenerate JSON types: all must degrade to an empty mapping.
MALFORMED_PAYLOADS: list[Any] = [
    {"data": {"dividends": []}},  # was: 'list' object has no attribute 'get'
    {"data": "N/A"},  # was: 'str' object has no attribute 'get'
    {"data": {"dividends": {"rows": "N/A"}}},  # non-list rows
    {"data": {"dividends": None}},
    {"data": {"dividends": [{"exOrEffDate": "12/03/2026", "amount": "$0.10"}]}},
    {"data": []},
    {"data": None},
    {"data": {}},
    {},
    [],
    "N/A",
    None,
]


def _mock_transport(payload: Any, calls: list[str]) -> httpx.MockTransport:
    """Return a transport that answers every request with ``payload`` as JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("payload", MALFORMED_PAYLOADS)
def test_parse_nasdaq_div_payload_returns_empty_for_non_dict_shapes(payload: Any) -> None:
    assert _parse_nasdaq_div_payload(payload) == {}


def test_parse_nasdaq_div_payload_skips_non_dict_rows() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    "bogus",
                    None,
                    ["nested"],
                    {"exOrEffDate": "09/01/2026", "amount": "$0.25"},
                ]
            }
        }
    }
    assert _parse_nasdaq_div_payload(payload) == {"2026-09-01": pytest.approx(0.25)}


def test_parse_nasdaq_div_payload_still_parses_valid_rows() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    {"exOrEffDate": "12/03/2026", "amount": "$3.98"},
                    {"exOrEffDate": "12/03/2026", "amount": "$0.52"},
                    {"exOrEffDate": "11/20/2026", "amount": "N/A"},
                    {"exOrEffDate": "N/A", "amount": "$1.00"},
                    {"exOrEffDate": "09/01/2026", "amount": "$0.80"},
                ]
            }
        }
    }
    divs = _parse_nasdaq_div_payload(payload)
    assert divs["2026-12-03"] == pytest.approx(4.50)  # same-day rows are summed
    assert divs["2026-09-01"] == pytest.approx(0.80)
    assert len(divs) == 2


@pytest.mark.parametrize("payload", MALFORMED_PAYLOADS)
def test_fetch_dividends_does_not_crash_on_malformed_payload(payload: Any) -> None:
    """Reproduces the incident: no AttributeError, and the breaker stays closed."""
    calls: list[str] = []
    with NasdaqClient(transport=_mock_transport(payload, calls)) as client:
        assert client.fetch_dividends("XYZ", is_etf=True) == {}
        assert client.fetch_dividends("XYZ", is_etf=True) == {}
    # A payload-shape problem is not a transport error, so both calls must have
    # reached the transport instead of short-circuiting on an open breaker.
    assert len(calls) == 2


def test_fetch_dividends_parses_valid_payload_offline() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    {"exOrEffDate": "12/03/2026", "amount": "$3.98"},
                    {"exOrEffDate": "12/03/2026", "amount": "$0.52"},
                ]
            }
        }
    }
    calls: list[str] = []
    with NasdaqClient(transport=_mock_transport(payload, calls)) as client:
        divs = client.fetch_dividends("PDBC", is_etf=True)
    assert calls == ["/api/quote/PDBC/dividends"]
    assert divs == {"2026-12-03": pytest.approx(4.50)}
