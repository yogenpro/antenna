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

    def fetch_submissions(self, cik, *, use_cache=True, force=False, history_since=None):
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


def test_multiday_sync_date_types_bronze_reuse_and_split_aligned_daily(tmp_path: Path) -> None:
    """Regression test:
    1. Multi-day sync mixing DuckDB Timestamp (base) and datetime.date (silver) never hits TypeError.
    2. Pre-existing Bronze bar parquets are reused without re-calling Massive.
    3. Post-cutoff 8:1 split keeps BOTH stocks and DAILY marketcap/EV/PE smooth across the split.
    4. Q3 10-Q filed in November with reportperiod <= cutoff appears in BOTH AR* and MR* Gold views.
    """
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

    stage = tmp_path / "seed_stage"
    stage.mkdir()
    base_tickers = pd.DataFrame(
        [
            {
                **{c: "" for c in TICKER_COLUMNS},
                "table": "SEP",
                "permaticker": "1001",
                "ticker": "SNDK",
                "name": "SANDISK CORP",
                "exchange": "NASDAQ",
                "isdelisted": "N",
                "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001234567",
            },
            {
                **{c: "" for c in TICKER_COLUMNS},
                "table": "SFP",
                "permaticker": "2001",
                "ticker": "PDBC",
                "name": "INVESCO PDBC",
                "exchange": "NASDAQ",
                "isdelisted": "N",
            },
        ]
    )
    base_tickers.to_parquet(stage / "tickers.parquet", index=False)
    # Include 2026-09-30 and 2026-10-29 base closes (stored as datetime64 via pandas/DuckDB)
    pd.DataFrame(
        [
            {"ticker": "SNDK", "date": pd.Timestamp("2026-09-30"), "open": 800.0, "high": 800.0, "low": 800.0, "close": 800.0, "volume": 10000.0, "closeadj": 800.0, "closeunadj": 800.0, "lastupdated": date(2026, 10, 29)},
            {"ticker": "SNDK", "date": pd.Timestamp("2026-10-29"), "open": 800.0, "high": 800.0, "low": 800.0, "close": 800.0, "volume": 10000.0, "closeadj": 800.0, "closeunadj": 800.0, "lastupdated": date(2026, 10, 29)},
        ]
    ).to_parquet(stage / "stocks.parquet", index=False)
    pd.DataFrame(
        [
            {"ticker": "PDBC", "date": pd.Timestamp("2026-10-29"), "open": 18.0, "high": 18.0, "low": 18.0, "close": 18.0, "volume": 50000.0, "closeadj": 18.0, "closeunadj": 18.0, "lastupdated": date(2026, 10, 29)},
        ]
    ).to_parquet(stage / "funds.parquet", index=False)
    sf1_row = {col: None for col in SF1_COLUMNS}
    sf1_row.update(
        {
            "ticker": "SNDK",
            "dimension": "ART",
            "calendardate": date(2026, 6, 30),
            "date": date(2026, 8, 5),
            "reportperiod": date(2026, 6, 30),
            "fiscalperiod": "2026-Q2",
            "lastupdated": date(2026, 8, 5),
            "sharesbas": 100_000_000.0,
            "sharefactor": 1.0,
            "debtusd": 2_000_000_000.0,
            "cashnequsd": 1_000_000_000.0,
            "netinccmnusd": 4_000_000_000.0,
            "equityusd": 20_000_000_000.0,
            "revenueusd": 16_000_000_000.0,
            "ebitusd": 5_000_000_000.0,
            "ebitdausd": 6_000_000_000.0,
        }
    )
    pd.DataFrame([sf1_row]).to_parquet(stage / "sf1.parquet", index=False)
    pd.DataFrame(
        [{"ticker": "SNDK", "date": date(2026, 10, 29), "lastupdated": date(2026, 10, 29), "ev": 81000.0, "evebit": 16.2, "evebitda": 13.5, "marketcap": 80000.0, "pb": 4.0, "pe": 20.0, "ps": 5.0}]
    ).to_parquet(stage / "daily.parquet", index=False)
    pd.DataFrame(columns=["date", "action", "ticker", "name", "value", "contraticker", "contraname"]).to_parquet(stage / "actions.parquet", index=False)
    pd.DataFrame(columns=["ticker", "date", "eventcodes"]).to_parquet(stage / "events.parquet", index=False)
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

    # Pre-seed 2026-10-30 Bronze bar file in remote store to test Bronze reuse!
    preseeded_bar = pd.DataFrame(
        [
            {"ticker": "SNDK", "date": date(2026, 10, 30), "open_unadj": 800.0, "high_unadj": 800.0, "low_unadj": 800.0, "close_unadj": 800.0, "volume_unadj": 10000.0, "vwap_unadj": 800.0, "transactions": 100},
            {"ticker": "PDBC", "date": date(2026, 10, 30), "open_unadj": 18.0, "high_unadj": 18.0, "low_unadj": 18.0, "close_unadj": 18.0, "volume_unadj": 50000.0, "vwap_unadj": 18.0, "transactions": 100},
        ]
    )
    pre_pq = stage / "pre_1030.parquet"
    preseeded_bar.to_parquet(pre_pq, index=False)
    store.put_file("bronze/bars/year=2026/date=2026-10-30.parquet", pre_pq)

    fetched_bar_days: list[date] = []

    class _SplitMassive:
        def fetch_grouped_bars(self, trading_date: date, *, adjusted: bool = False) -> pd.DataFrame:
            fetched_bar_days.append(trading_date)
            # 8:1 split on 2026-11-02 (Monday): SNDK drops from $800 -> $100, volume 10k -> 80k
            sndk_px = 100.0 if trading_date >= date(2026, 11, 2) else 800.0
            sndk_vol = 80000.0 if trading_date >= date(2026, 11, 2) else 10000.0
            # PDBC $4.50 special div on 2026-11-03 (Tuesday): drops from $18.00 -> $13.50
            pdbc_px = 13.5 if trading_date >= date(2026, 11, 3) else 18.0
            return pd.DataFrame(
                [
                    {"ticker": "SNDK", "date": trading_date, "open_unadj": sndk_px, "high_unadj": sndk_px, "low_unadj": sndk_px, "close_unadj": sndk_px, "volume_unadj": sndk_vol, "vwap_unadj": sndk_px, "transactions": 100},
                    {"ticker": "PDBC", "date": trading_date, "open_unadj": pdbc_px, "high_unadj": pdbc_px, "low_unadj": pdbc_px, "close_unadj": pdbc_px, "volume_unadj": 50000.0, "vwap_unadj": pdbc_px, "transactions": 100},
                ]
            )

        def fetch_splits(self, start_date, end_date):
            return [{"ticker": "SNDK", "execution_date": "2026-11-02", "split_from": 1, "split_to": 8}]

        def fetch_dividends(self, start_date, end_date):
            # Include a mutual fund (VFIAX) to verify universe filtering drops non-exchange MFs!
            return [
                {"ticker": "PDBC", "ex_dividend_date": "2026-11-03", "cash_amount": 4.5, "currency": "USD"},
                {"ticker": "VFIAX", "ex_dividend_date": "2026-11-03", "cash_amount": 1.25, "currency": "USD"},
            ]

    class _MultiNasdaq:
        def fetch_symbol_directory(self, observed_date=None):
            return pd.DataFrame(
                [
                    {"observed_date": observed_date, "ticker": "SNDK", "name": "SANDISK CORP", "exchange": "NASDAQ", "is_etf": False, "source_list": "nasdaqlisted"},
                    {"observed_date": observed_date, "ticker": "PDBC", "name": "INVESCO PDBC", "exchange": "NASDAQ", "is_etf": True, "source_list": "nasdaqlisted"},
                ]
            )

        def fetch_dividends(self, ticker, *, is_etf=True):
            return {}

    class _Q3Sec:
        def fetch_company_tickers_exchange(self):
            return pd.DataFrame([{"cik": 1234567, "name": "SanDisk Corp", "ticker": "SNDK", "exchange": "Nasdaq"}])

        def fetch_master_idx_delta(self, since_date, until_date=None):
            return MasterIndexDelta(fundamental_ciks={1234567}, event_ciks=set(), delisting_ciks=set(), total_rows_scanned=1)

        def fetch_submissions(self, cik, *, use_cache=True, force=False, history_since=None):
            return {"filings": {"recent": {"form": ["10-Q"], "filingDate": ["2026-11-03"], "items": [[]]}}}

        def fetch_companyfacts(self, cik, *, use_cache=True, force=False):
            # Minimal Q3 2026 10-Q filed 2026-11-03 for reportperiod 2026-09-30
            return {
                "facts": {
                    "us-gaap": {
                        "Revenues": {"units": {"USD": [{"start": "2026-07-01", "end": "2026-09-30", "val": 4_500_000_000, "filed": "2026-11-03", "form": "10-Q", "frame": "CY2026Q3"}]}},
                        "NetIncomeLoss": {"units": {"USD": [{"start": "2026-07-01", "end": "2026-09-30", "val": 1_100_000_000, "filed": "2026-11-03", "form": "10-Q", "frame": "CY2026Q3"}]}},
                        "Assets": {"units": {"USD": [{"end": "2026-09-30", "val": 30_000_000_000, "filed": "2026-11-03", "form": "10-Q"}]}},
                        "StockholdersEquity": {"units": {"USD": [{"end": "2026-09-30", "val": 21_000_000_000, "filed": "2026-11-03", "form": "10-Q"}]}},
                        "CommonStockSharesOutstanding": {"units": {"shares": [{"end": "2026-09-30", "val": 100_000_000, "filed": "2026-11-03", "form": "10-Q"}]}},
                    }
                }
            }

    stats = sync_daily(
        cfg,
        store=store,
        cache=EphemeralCache(cache_dir, min_free_bytes=1024),
        massive=_SplitMassive(),  # type: ignore[arg-type]
        alpaca=_FakeAlpaca(),     # type: ignore[arg-type]
        nasdaq=_MultiNasdaq(),    # type: ignore[arg-type]
        sec=_Q3Sec(),             # type: ignore[arg-type]
        until_date="2026-11-03",
    )
    assert stats["status"] == "ok"
    assert stats["days_processed"] == 3
    assert stats["bronze_bars_reused"] == 1
    # 2026-10-30 was reused from Bronze; only 11-02 and 11-03 hit Massive!
    assert fetched_bar_days == [date(2026, 11, 2), date(2026, 11, 3)]
    assert stats["anomaly_count"] == 0

    mirror = tmp_path / "mirror"
    pull_mirror(store, mirror)
    with AntennaGoldReader(mirror) as gold:
        # 1. Mutual fund VFIAX was filtered out of Gold actions
        acts = gold.query("SELECT ticker, action, value FROM actions")
        assert "VFIAX" not in set(acts["ticker"])
        assert set(acts["ticker"]) == {"SNDK", "PDBC"}

        # 2. SNDK 8:1 split: close is continuously $100 across 10/29, 10/30, 11/02, 11/03!
        sndk = gold.query("SELECT date, close, closeunadj, volume FROM stocks WHERE ticker='SNDK' AND date >= DATE '2026-10-29' ORDER BY date")
        assert len(sndk) == 4
        assert all(abs(c - 100.0) < 1e-6 for c in sndk["close"])
        assert list(sndk["closeunadj"]) == [800.0, 800.0, 100.0, 100.0]
        assert all(abs(v - 80000.0) < 1e-6 for v in sndk["volume"])

        # 3. PDBC $4.50 special div: closeadj is continuously $13.50 across 10/29..11/03!
        pdbc = gold.query("SELECT date, close, closeadj FROM funds WHERE ticker='PDBC' ORDER BY date")
        assert all(abs(ca - 13.5) < 1e-6 for ca in pdbc["closeadj"])

        # 4. DAILY marketcap stays $80,000M smooth across the 8:1 split on 11/02 & 11/03!
        d_sndk = gold.query("SELECT date, marketcap, ev, pe FROM daily WHERE ticker='SNDK' ORDER BY date")
        assert len(d_sndk) == 4
        assert all(abs(m - 80000.0) < 1e-3 for m in d_sndk["marketcap"])
        assert all(abs(e - 81000.0) < 1e-3 for e in d_sndk["ev"])

        # 5. Q3 2026 10-Q filed 2026-11-03 (reportperiod 2026-09-30) appears in BOTH ARQ and MRQ!
        sf1_q3 = gold.query("SELECT dimension, date, reportperiod, revenue, price FROM fundamentals WHERE ticker='SNDK' AND reportperiod = DATE '2026-09-30' ORDER BY dimension")
        assert set(sf1_q3["dimension"]) == {"ARQ", "MRQ"}
        mrq_row = sf1_q3[sf1_q3["dimension"] == "MRQ"].iloc[0]
        assert str(mrq_row["date"])[:10] == "2026-09-30"
        assert float(mrq_row["revenue"]) == 4_500_000_000.0
