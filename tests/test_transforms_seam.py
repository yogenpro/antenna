"""Tests for retroactive split/dividend seam adjustments and ticker recycling."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from antenna.gold import AntennaGoldReader
from antenna.transforms.adjustments import build_adjustment_factors
from antenna.transforms.sf1 import SF1_COLUMNS
from antenna.transforms.tickers import TICKER_COLUMNS, update_tickers_master


def test_seam_split_and_special_dividend_exact_continuity(tmp_path: Path) -> None:
    """Verify SNDK-like 8:1 post-cutoff split and PDBC-like post-cutoff special dividend across seam."""
    mirror = tmp_path / "mirror"
    base_dir = mirror / "base" / "sharadar-20261029"
    silver_dir = mirror / "silver"
    (base_dir / "stocks").mkdir(parents=True)
    (base_dir / "funds").mkdir(parents=True)
    (base_dir / "fundamentals").mkdir(parents=True)
    (silver_dir / "prices_unadj").mkdir(parents=True)
    (silver_dir / "fundamentals").mkdir(parents=True)

    # Base Sharadar data (<= 2026-10-29):
    # SNDK closed at $160 unadj/adj on 2026-10-29, volume 1000
    pd.DataFrame(
        [
            {
                "ticker": "SNDK",
                "date": date(2026, 10, 29),
                "open": 156.0,
                "high": 164.0,
                "low": 152.0,
                "close": 160.0,
                "volume": 1000.0,
                "closeadj": 160.0,
                "closeunadj": 160.0,
                "lastupdated": date(2026, 10, 29),
            }
        ]
    ).to_parquet(base_dir / "stocks" / "year=2026.parquet", index=False)

    # PDBC closed at $20 on 2026-10-29
    pd.DataFrame(
        [
            {
                "ticker": "PDBC",
                "date": date(2026, 10, 29),
                "open": 20.0,
                "high": 20.0,
                "low": 20.0,
                "close": 20.0,
                "volume": 5000.0,
                "closeadj": 20.0,
                "closeunadj": 20.0,
                "lastupdated": date(2026, 10, 29),
            }
        ]
    ).to_parquet(base_dir / "funds" / "year=2026.parquet", index=False)

    # Base actions: SNDK paid $0.80 pre-split div on 2026-09-01
    pd.DataFrame(
        [
            {
                "date": date(2026, 9, 1),
                "action": "dividend",
                "ticker": "SNDK",
                "name": "SANDISK",
                "value": 0.80,
                "contraticker": "N/A",
                "contraname": "N/A",
            }
        ]
    ).to_parquet(base_dir / "actions.parquet", index=False)

    # Base SF1: SNDK pre-split eps=8.0, sharesbas=100, price=160, marketcap=16000
    sf1_row = {col: None for col in SF1_COLUMNS}
    sf1_row.update(
        {
            "ticker": "SNDK",
            "dimension": "ARQ",
            "calendardate": date(2026, 9, 30),
            "date": date(2026, 10, 20),
            "reportperiod": date(2026, 9, 30),
            "fiscalperiod": "2026-Q3",
            "lastupdated": date(2026, 10, 20),
            "eps": 8.0,
            "epsdil": 8.0,
            "epsusd": 8.0,
            "sharesbas": 100.0,
            "shareswa": 100.0,
            "shareswadil": 100.0,
            "price": 160.0,
            "marketcap": 16000.0,
        }
    )
    pd.DataFrame([sf1_row]).to_parquet(base_dir / "fundamentals" / "year=2026.parquet", index=False)

    # Silver extension unadjusted prices (>= 2026-10-30):
    # SNDK: 2026-11-19 close_unadj=200 (pre-split), 2026-11-20 8:1 split -> close_unadj=25 (0% true return!)
    # PDBC: 2026-12-02 close_unadj=20.00, 2026-12-03 ex-div $4.00 -> close_unadj=16.00 (0% total return!)
    silver_px = pd.DataFrame(
        [
            {"ticker": "SNDK", "date": date(2026, 11, 19), "open_unadj": 200.0, "high_unadj": 200.0, "low_unadj": 200.0, "close_unadj": 200.0, "volume_unadj": 500.0, "vwap_unadj": 200.0, "transactions": 10, "asset_table": "SEP", "lastupdated": date(2026, 12, 3)},
            {"ticker": "SNDK", "date": date(2026, 11, 20), "open_unadj": 25.0, "high_unadj": 25.0, "low_unadj": 25.0, "close_unadj": 25.0, "volume_unadj": 4000.0, "vwap_unadj": 25.0, "transactions": 10, "asset_table": "SEP", "lastupdated": date(2026, 12, 3)},
            {"ticker": "PDBC", "date": date(2026, 12, 2), "open_unadj": 20.0, "high_unadj": 20.0, "low_unadj": 20.0, "close_unadj": 20.0, "volume_unadj": 1000.0, "vwap_unadj": 20.0, "transactions": 10, "asset_table": "SFP", "lastupdated": date(2026, 12, 3)},
            {"ticker": "PDBC", "date": date(2026, 12, 3), "open_unadj": 16.0, "high_unadj": 16.0, "low_unadj": 16.0, "close_unadj": 16.0, "volume_unadj": 1000.0, "vwap_unadj": 16.0, "transactions": 10, "asset_table": "SFP", "lastupdated": date(2026, 12, 3)},
        ]
    )
    silver_px.to_parquet(silver_dir / "prices_unadj" / "year=2026.parquet", index=False)

    actions_ext = pd.DataFrame(
        [
            {"date": date(2026, 11, 20), "action": "split", "ticker": "SNDK", "name": "SANDISK", "value_unadj": 8.0, "contraticker": "N/A", "contraname": "N/A", "source": "massive"},
            {"date": date(2026, 12, 3), "action": "dividend", "ticker": "PDBC", "name": "INVESCO PDBC", "value_unadj": 4.0, "contraticker": "N/A", "contraname": "N/A", "source": "nasdaq"},
        ]
    )
    actions_ext.to_parquet(silver_dir / "actions_ext.parquet", index=False)

    unadj_closes = pd.concat(
        [
            pd.DataFrame([{"ticker": "SNDK", "date": date(2026, 10, 29), "close_unadj": 160.0}, {"ticker": "PDBC", "date": date(2026, 10, 29), "close_unadj": 20.0}]),
            silver_px[["ticker", "date", "close_unadj"]],
        ],
        ignore_index=True,
    )
    factors = build_adjustment_factors(actions_ext, unadj_closes, base_cutoff_date="2026-10-29")
    factors.to_parquet(silver_dir / "adjustment_factors.parquet", index=False)

    with AntennaGoldReader(mirror, snapshot_id="sharadar-20261029", base_cutoff_date="2026-10-29") as gold:
        sndk = gold.query("SELECT * FROM stocks WHERE ticker = 'SNDK' ORDER BY date")
        assert list(sndk["close"]) == pytest.approx([20.0, 25.0, 25.0])
        assert list(sndk["closeadj"]) == pytest.approx([20.0, 25.0, 25.0])
        assert list(sndk["closeunadj"]) == pytest.approx([160.0, 200.0, 25.0])
        assert list(sndk["volume"]) == pytest.approx([8000.0, 4000.0, 4000.0])

        pdbc = gold.query("SELECT * FROM funds WHERE ticker = 'PDBC' ORDER BY date")
        # Factor = (20 - 4) / 20 = 0.80 -> closeadj is flat at $16 across the $4 dividend!
        assert list(pdbc["close"]) == pytest.approx([20.0, 20.0, 16.0])
        assert list(pdbc["closeadj"]) == pytest.approx([16.0, 16.0, 16.0])

        act = gold.query("SELECT * FROM actions WHERE ticker = 'SNDK' ORDER BY date")
        # Historical $0.80 dividend is split-adjusted to $0.10 after 8:1 split!
        assert float(act.loc[act["action"] == "dividend", "value"].iloc[0]) == pytest.approx(0.10)

        sf1 = gold.query("SELECT eps, sharesbas, price, marketcap FROM fundamentals WHERE ticker = 'SNDK'")
        assert float(sf1["eps"].iloc[0]) == pytest.approx(1.0)
        assert float(sf1["sharesbas"].iloc[0]) == pytest.approx(800.0)
        assert float(sf1["price"].iloc[0]) == pytest.approx(20.0)
        assert float(sf1["marketcap"].iloc[0]) == pytest.approx(16000.0)


def test_ticker_recycling_renames_old_delisted_entity() -> None:
    base_row = {c: "" for c in TICKER_COLUMNS}
    base_row.update(
        {
            "table": "SEP",
            "permaticker": "111111",
            "ticker": "XYZ",
            "name": "OLD XYZ CORP",
            "exchange": "NYSE",
            "isdelisted": "Y",
            "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000000111",
        }
    )
    existing = pd.DataFrame([base_row], columns=TICKER_COLUMNS)
    symdir = pd.DataFrame(
        [{"observed_date": date(2026, 11, 5), "ticker": "XYZ", "name": "NEW XYZ INC", "exchange": "NASDAQ", "is_etf": False, "source_list": "nasdaqlisted"}]
    )
    sec_ex = pd.DataFrame([{"cik": 222222, "ticker": "XYZ", "name": "NEW XYZ INC", "exchange": "Nasdaq"}])

    updated, actions = update_tickers_master(
        existing,
        observed_date=date(2026, 11, 5),
        symdir_df=symdir,
        sec_exchange_df=sec_ex,
        traded_tickers={"XYZ"},
    )
    old_entity = updated[updated["permaticker"] == "111111"]
    assert old_entity["ticker"].iloc[0] == "XYZ1"
    new_sep = updated[(updated["ticker"] == "XYZ") & (updated["table"] == "SEP")]
    assert len(new_sep) == 1
    assert int(new_sep["permaticker"].iloc[0]) >= 900_000_000
    assert any(a["action"] == "listed" and a["ticker"] == "XYZ" for a in actions)
