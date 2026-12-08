"""Offline regression tests for Nasdaq dividend payload parsing and fetching."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from antenna.collectors.nasdaq import NasdaqClient, _parse_nasdaq_div_payload


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        ["unexpected"],
        "N/A",
        123,
        {},
        {"data": None},
        {"data": "N/A"},
        {"data": []},
        {"data": ["unexpected"]},
        {"data": {"dividends": None}},
        {"data": {"dividends": []}},
        {"data": {"dividends": ["N/A"]}},
        {"data": {"dividends": "N/A"}},
        {"data": {"dividends": {"rows": None}}},
        {"data": {"dividends": {"rows": "N/A"}}},
        {"data": {"dividends": {"rows": {}}}},
        {"data": {"dividends": {"rows": [None, "N/A", 123, []]}}},
    ],
)
def test_parse_nasdaq_div_payload_handles_malformed_shapes(payload: Any) -> None:
    assert _parse_nasdaq_div_payload(payload) == {}


def test_parse_nasdaq_div_payload_valid_and_mixed_rows() -> None:
    payload = {
        "data": {
            "dividends": {
                "rows": [
                    None,
                    "N/A",
                    {"exOrEffDate": "08/12/2024", "amount": "$0.25"},
                    {"exOrEffDate": "08/12/2024", "amount": "$0.75"},
                    {"exOrEffDate": "11/15/2024", "amount": "$1.10"},
                    {"exOrEffDate": "11/15/2024", "amount": 0.40},
                    {"exOrEffDate": "N/A", "amount": "$0.50"},
                    {"exOrEffDate": "08/12/2024", "amount": "N/A"},
                    {"exOrEffDate": "08/12/2024", "amount": "$0.00"},
                    {"exOrEffDate": "08/12/2024", "amount": "-$0.10"},
                    {"exOrEffDate": "08/12/2024", "amount": "inf"},
                    {"exOrEffDate": "08/12/2024", "amount": True},
                    {"exOrEffDate": ["08/12/2024"], "amount": "$0.50"},
                    {"exOrEffDate": "NaT", "amount": "$0.50"},
                ]
            }
        }
    }
    parsed = _parse_nasdaq_div_payload(payload)
    assert set(parsed.keys()) == {"2024-08-12", "2024-11-15"}
    assert parsed["2024-08-12"] == pytest.approx(1.0)
    assert parsed["2024-11-15"] == pytest.approx(1.5)


def test_fetch_dividends_offline_non_dict_payloads_preserve_client_state() -> None:
    responses: list[Any] = [
        {"data": {"dividends": []}},
        {"data": {"dividends": ["N/A"]}},
        {"data": "N/A"},
        {"data": {"dividends": {"rows": "N/A"}}},
        {
            "data": {
                "dividends": {
                    "rows": [
                        {"exOrEffDate": "12/20/2024", "amount": "$0.42"},
                    ]
                }
            }
        },
    ]
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        idx = len(calls)
        calls.append(str(request.url))
        return httpx.Response(200, json=responses[idx])

    with NasdaqClient(transport=httpx.MockTransport(handler)) as client:
        assert client.fetch_dividends("NOHIST1") == {}
        assert client.fetch_dividends("NOHIST2") == {}
        assert client.fetch_dividends("NOHIST3") == {}
        assert client.fetch_dividends("NOHIST4") == {}
        valid = client.fetch_dividends("PAYER")

    assert len(calls) == 5
    assert set(valid.keys()) == {"2024-12-20"}
    assert valid["2024-12-20"] == pytest.approx(0.42)
