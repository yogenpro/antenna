"""End-to-end synthetic sync -> wipe local cache -> rehydrate/pull -> Gold query & export test."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import pandas as pd

from antenna.collectors.sec_edgar import MasterIndexDelta
from antenna.config import AppConfig
from antenna.gold import AntennaGoldReader, pull_mirror
from antenna.pipeline import sync_daily
from antenna.storage import EphemeralCache, LocalFileObjectStore
from antenna.transforms.sf1 import SF1_COLUMNS
from antenna.transforms.tickers import TICKER_COLUMNS


class _FakeMassive:
    def fetch_grouped_bars(self, trading_date: date, *, adjusted: bool = False) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"ticker": "AAPL", "date": trading_date, "open_unadj": 200.0, "high_unadj": 205.0, "low_unadj": 199.0, "close_unadj": 204.0, "volume_unadj": 50000.0, "vwap_unadj": 202.0, "transactions": 1000},
                {"ticker": "SPY", "date": trading_date, "open_unadj": 500.0, "high_unadj": 502.0, "low_unadj": 499.0, "close_unadj": 501.0, "volume_unadj": 90000.0, "vwap_unadj": 500.5, "transactions": 2000},
            ]
        )

    def fetch_splits(self, start_date, end_date):
        return []

    def fetch_dividends(self, start_date, end_date):
        return [{"ticker": "SPY", "ex_dividend_date": "2026-10-30", "cash_amount": 1.0, "currency": "USD"}]


class _FakeAlpaca:
    def fetch_actions(self, start_date, end_date):
        return {}


class _FakeNasdaq:
    def fetch_symbol_directory(self, observed_date=None):
        return pd.DataFrame(
            [
                {"observed_date": observed_date, "ticker": "AAPL", "name": "APPLE INC", "exchange": "NASDAQ", "is_etf": False, "source_list": "nasdaqlisted"},
                {"observed_date": observed_date, "ticker": "SPY", "name": "SPDR S&P 500", "exchange": "NYSEARCA", "is_etf": True, "source_list": "otherlisted"},
            ]
        )

    def fetch_dividends(self, ticker, *, is_etf=True):
        return {}


class _FakeSec:
    def fetch_company_tickers_exchange(self):
        return pd.DataFrame([{"cik": 320193, "name": "Apple Inc.", "ticker": "AAPL", "exchange": "Nasdaq"}])

    def fetch_master_idx_delta(self, since_date, until_date=None):
        return MasterIndexDelta(fundamental_ciks=set(), event_ciks={320193}, delisting_ciks=set(), total_rows_scanned=5)

    def fetch_submissions(self, cik, *, use_cache=True, force=False):
        return {
            "filings": {
                "recent": {
                    "form": ["8-K"],
                    "filingDate": ["2026-10-30"],
                    "items": [["2.02", "9.01"]],
                }
            }
        }

    def fetch_companyfacts(self, cik, *, use_cache=True, force=False):
        return None


def test_end_to_end_sync_wipe_rehydrate_and_export(tmp_path: Path) -> None:
    store = LocalFileObjectStore(tmp_path / "b2_remote")
    cache_dir = tmp_path / "ephemeral_cache"
    cfg = AppConfig(
        s3_endpoint="https://s3.us-west-004.backblazeb2.com",
        s3_region="us-west-004",
        s3_bucket="test",
        s3_prefix="",
        sec_user_agent="AntennaTest/1.0 (test@example.com)",
        b2_credentials_file=tmp_path / "b2.json",
        providers_credentials_file=tmp_path / "prov.json",
        cache_dir=cache_dir,
        min_free_bytes=1024,
    )

    # Seed minimal base/sharadar-20261029 snapshot in fake B2
    stage = tmp_path / "seed_stage"
    stage.mkdir()
    base_tickers = pd.DataFrame(
        [
            {**{c: "" for c in TICKER_COLUMNS}, "table": "SEP", "permaticker": "1001", "ticker": "AAPL", "name": "APPLE INC", "exchange": "NASDAQ", "isdelisted": "N", "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193"},
            {**{c: "" for c in TICKER_COLUMNS}, "table": "SFP", "permaticker": "2001", "ticker": "SPY", "name": "SPDR S&P 500", "exchange": "NYSEARCA", "isdelisted": "N"},
        ]
    )
    base_tickers.to_parquet(stage / "tickers.parquet", index=False)
    pd.DataFrame([{"ticker": "AAPL", "date": date(2026, 10, 29), "open": 199.0, "high": 201.0, "low": 198.0, "close": 200.0, "volume": 40000.0, "closeadj": 200.0, "closeunadj": 200.0, "lastupdated": date(2026, 10, 29)}]).to_parquet(stage / "stocks.parquet", index=False)
    pd.DataFrame([{"ticker": "SPY", "date": date(2026, 10, 29), "open": 500.0, "high": 500.0, "low": 500.0, "close": 500.0, "volume": 80000.0, "closeadj": 500.0, "closeunadj": 500.0, "lastupdated": date(2026, 10, 29)}]).to_parquet(stage / "funds.parquet", index=False)
    sf1_row = {col: None for col in SF1_COLUMNS}
    sf1_row.update({"ticker": "AAPL", "dimension": "ART", "calendardate": date(2026, 9, 30), "date": date(2026, 10, 25), "reportperiod": date(2026, 9, 30), "fiscalperiod": "2026-Q3", "lastupdated": date(2026, 10, 25), "sharesbas": 1000000000.0, "sharefactor": 1.0, "debtusd": 50000000000.0, "cashnequsd": 30000000000.0, "netinccmnusd": 10000000000.0, "equityusd": 20000000000.0, "revenueusd": 100000000000.0, "ebitusd": 15000000000.0, "ebitdausd": 20000000000.0})
    pd.DataFrame([sf1_row]).to_parquet(stage / "sf1.parquet", index=False)
    pd.DataFrame([{"ticker": "AAPL", "date": date(2026, 10, 29), "lastupdated": date(2026, 10, 29), "ev": 220000.0, "evebit": 14.7, "evebitda": 11.0, "marketcap": 200000.0, "pb": 10.0, "pe": 20.0, "ps": 2.0}]).to_parquet(stage / "daily.parquet", index=False)
    pd.DataFrame([{"date": date(2026, 10, 1), "action": "dividend", "ticker": "SPY", "name": "SPDR", "value": 1.5, "contraticker": "N/A", "contraname": "N/A"}]).to_parquet(stage / "actions.parquet", index=False)
    pd.DataFrame([{"ticker": "AAPL", "date": date(2026, 10, 10), "eventcodes": "81"}]).to_parquet(stage / "events.parquet", index=False)
    pd.DataFrame([{"table": "SEP", "indicator": "close", "isfilter": "N", "isprimarykey": "N", "title": "Close", "description": "Close", "unittype": "USD"}]).to_parquet(stage / "descriptions.parquet", index=False)

    base_files = {
        "tickers": ("tickers.parquet", stage / "tickers.parquet", None),
        "stocks": ("stocks/year=2026.parquet", stage / "stocks.parquet", 2026),
        "funds": ("funds/year=2026.parquet", stage / "funds.parquet", 2026),
        "fundamentals": ("fundamentals/year=2026.parquet", stage / "sf1.parquet", 2026),
        "daily": ("daily/year=2026.parquet", stage / "daily.parquet", 2026),
        "actions": ("actions.parquet", stage / "actions.parquet", None),
        "events": ("events.parquet", stage / "events.parquet", None),
        "descriptions": ("descriptions.parquet", stage / "descriptions.parquet", None),
    }
    bm = {"schema_version": 1, "cutoff_date": "2026-10-29", "tables": {}}
    for tbl, (rel, src, yr) in base_files.items():
        info = store.put_file(f"base/sharadar-20261029/{rel}", src)
        entry = {"path": rel, "bytes": info.size, "sha256": info.sha256}
        if yr is not None:
            entry["year"] = yr
        bm["tables"][tbl] = {"files": [entry]}
    store.put_json("base/sharadar-20261029/base_manifest.json", bm)

    # 1. Run daily sync for 2026-10-30
    stats = sync_daily(
        cfg,
        store=store,
        cache=EphemeralCache(cache_dir, min_free_bytes=1024),
        massive=_FakeMassive(),  # type: ignore[arg-type]
        alpaca=_FakeAlpaca(),    # type: ignore[arg-type]
        nasdaq=_FakeNasdaq(),    # type: ignore[arg-type]
        sec=_FakeSec(),          # type: ignore[arg-type]
        until_date="2026-10-30",
    )
    assert stats["status"] == "ok"
    assert stats["days_processed"] == 1
    assert stats["sec_events_added"] == 1

    # 2. Wipe ephemeral cache completely (simulates VPS disk wipe!) and pull into fresh mirror
    shutil.rmtree(cache_dir)
    mirror = tmp_path / "consumer_mirror"
    pull_res = pull_mirror(store, mirror)
    assert pull_res["downloaded"] >= 10

    # 3. Query Gold views seamlessly across 2026-10-29 -> 2026-10-30
    with AntennaGoldReader(mirror) as gold:
        aapl = gold.query("SELECT date, close, closeunadj FROM stocks WHERE ticker = 'AAPL' ORDER BY date")
        assert len(aapl) == 2
        assert list(aapl["close"]) == [200.0, 204.0]

        spy = gold.query("SELECT date, close, closeadj FROM funds WHERE ticker = 'SPY' ORDER BY date")
        assert len(spy) == 2
        # $1 div on 10/30 off $500 prior close -> 10/29 closeadj = 500 * (499/500) = 499.0!
        assert abs(float(spy["closeadj"].iloc[0]) - 499.0) < 1e-6
        assert abs(float(spy["closeadj"].iloc[1]) - 501.0) < 1e-6

        daily = gold.query("SELECT date, marketcap, ev FROM daily WHERE ticker = 'AAPL' ORDER BY date")
        assert len(daily) == 2
        assert float(daily["marketcap"].iloc[1]) == 204000.0
        assert float(daily["ev"].iloc[1]) == 224000.0

        ev = gold.query("SELECT date, eventcodes FROM events WHERE ticker = 'AAPL' ORDER BY date")
        assert list(ev["eventcodes"]) == ["81", "22|91"]

        # Export to both Parquet and Sharadar CSV-ZIP formats
        exp_pq = gold.export_tables(tmp_path / "exp_pq", fmt="parquet")
        assert exp_pq["stocks"]["rows"] == 2
        exp_zip = gold.export_tables(tmp_path / "exp_zip", fmt="csv-zip", tables=("stocks", "daily"))
        assert Path(exp_zip["stocks"]["file"]).is_file()
