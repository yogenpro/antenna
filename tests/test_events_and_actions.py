"""Tests for SEC 8-K/13D/13G EVENTS mapping, multi-source ACTIONS reconciliation, and anomalies."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from antenna.collectors.massive import normalize_sharadar_ticker
from antenna.transforms.actions import detect_price_anomalies, reconcile_actions
from antenna.transforms.events import extract_events_from_submissions, map_8k_item_to_code


def test_sharadar_ticker_normalization() -> None:
    assert normalize_sharadar_ticker("ABRpD") == "ABR-PD"
    assert normalize_sharadar_ticker("BACpB") == "BAC-PB"
    assert normalize_sharadar_ticker("ABR-PD") == "ABR-PD"
    assert normalize_sharadar_ticker("ABR.PD") == "ABR-PD"
    assert normalize_sharadar_ticker("BRK-B") == "BRK.B"
    assert normalize_sharadar_ticker("BRK/B") == "BRK.B"
    assert normalize_sharadar_ticker("AAPL") == "AAPL"


def test_eventcodes_mapping_and_dedup() -> None:
    assert map_8k_item_to_code("1.01") == 11
    assert map_8k_item_to_code("2.02") == 22
    assert map_8k_item_to_code("5.02") == 52
    assert map_8k_item_to_code("9.01") == 91
    assert map_8k_item_to_code("9.99") is None

    submissions = {
        "filings": {
            "recent": {
                "form": ["8-K", "8-K/A", "SC 13G", "NT 10-Q", "10-Q"],
                "filingDate": ["2026-11-03", "2026-11-03", "2026-11-05", "2026-11-06", "2026-11-07"],
                "items": [["2.02", "9.01"], ["1.01", "2.02"], [], [], []],
            }
        }
    }
    df = extract_events_from_submissions("TEST", submissions, start_date="2026-11-01")
    assert len(df) == 3
    by_d = dict(zip(df["date"], df["eventcodes"], strict=True))
    assert by_d[date(2026, 11, 3)] == "11|22|91"
    assert by_d[date(2026, 11, 5)] == "34"
    assert by_d[date(2026, 11, 6)] == "36"


def test_actions_reconciliation_precedence_and_same_day_div_sum() -> None:
    massive_splits = [
        {"ticker": "SNDK", "execution_date": "2026-11-20", "split_from": 1, "split_to": 8}
    ]
    massive_divs = [
        {"ticker": "PDBC", "ex_dividend_date": "2026-12-03", "cash_amount": 0.50, "currency": "USD"},
        {"ticker": "PDBC", "ex_dividend_date": "2026-12-03", "cash_amount": 3.98, "currency": "USD"},
    ]
    alpaca_ca = {
        "forward_splits": [{"symbol": "SNDK", "ex_date": "2026-11-20", "old_rate": 1, "new_rate": 8}],
        "stock_dividends": [{"symbol": "SCCO", "ex_date": "2026-11-03", "rate": 1.0106, "additional_rate": 0.0106}],
        "cash_dividends": [{"symbol": "PDBC", "ex_date": "2026-12-03", "rate": 4.00}],
        "cash_mergers": [{"acquiree_symbol": "OLDM", "acquirer_symbol": "BIGC", "effective_date": "2026-11-15", "rate": 42.5}],
    }
    rec = reconcile_actions(None, massive_splits=massive_splits, massive_divs=massive_divs, alpaca_ca=alpaca_ca)
    df = rec.actions_df
    pdbc = df[(df["ticker"] == "PDBC") & (df["action"] == "dividend")]
    assert len(pdbc) == 1
    assert float(pdbc["value_unadj"].iloc[0]) == pytest.approx(4.48)
    assert pdbc["source"].iloc[0] == "massive"
    # Alpaca stock_dividends.rate (1.0106) is total multiplier, NOT 1 + 1.0106!
    scco = df[(df["ticker"] == "SCCO") & (df["action"] == "split")]
    assert len(scco) == 1
    assert float(scco["value_unadj"].iloc[0]) == pytest.approx(1.0106)
    # Massive (4.48) vs Alpaca (4.00) differs by >3% -> discrepancy recorded!
    assert any(d["kind"] == "dividend_mismatch" and d["ticker"] == "PDBC" for d in rec.discrepancies)
    # Cash merger captured cleanly from Alpaca
    assert any((df["ticker"] == "OLDM") & (df["action"] == "acquisitioncash"))


def test_unexplained_overnight_anomaly_detector() -> None:
    prev = pd.DataFrame(
        [
            {"ticker": "GOOD", "close_unadj": 100.0},
            {"ticker": "MISSED", "close_unadj": 50.0},
            {"ticker": "SPLITOK", "close_unadj": 200.0},
        ]
    )
    curr = pd.DataFrame(
        [
            {"ticker": "GOOD", "date": date(2026, 11, 20), "close_unadj": 102.0},
            {"ticker": "MISSED", "date": date(2026, 11, 20), "close_unadj": 25.0},
            {"ticker": "SPLITOK", "date": date(2026, 11, 20), "close_unadj": 25.0},
        ]
    )
    act = pd.DataFrame([{"ticker": "SPLITOK", "action": "split"}])
    anoms = detect_price_anomalies(prev, curr, act)
    assert len(anoms) == 1
    assert anoms[0]["ticker"] == "MISSED"
    assert anoms[0]["pct_move"] == pytest.approx(-50.0)
