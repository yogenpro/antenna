"""Tests for secret-redacted incident reporting and zero-write --dry-run sync replay."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from antenna import cli
from antenna.collectors.sec_edgar import MasterIndexDelta
from antenna.config import AppConfig
from antenna.incident import (
    ReadOnlyDryRunStore,
    build_incident_report,
    scrub_text,
    upload_incident_best_effort,
)
from antenna.pipeline import sync_daily
from antenna.storage import EphemeralCache, LocalFileObjectStore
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
        return []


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
        return MasterIndexDelta(fundamental_ciks=set(), event_ciks=set(), delisting_ciks=set(), total_rows_scanned=0)

    def fetch_submissions(self, cik, *, use_cache=True, force=False, history_since=None):
        return {}

    def fetch_companyfacts(self, cik, *, use_cache=True, force=False):
        return None


def _make_cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        s3_endpoint="https://s3.us-west-004.backblazeb2.com",
        s3_region="us-west-004",
        s3_bucket="test",
        s3_prefix="",
        sec_user_agent="AntennaTest/1.0 (test@example.com)",
        b2_credentials_file=tmp_path / "b2.json",
        providers_credentials_file=tmp_path / "prov.json",
        cache_dir=tmp_path / "cache",
        min_free_bytes=1024,
    )


def test_scrub_and_build_incident_report_strips_secrets() -> None:
    secret_key = "SUPER_SECRET_MASSIVE_KEY_987654"
    try:
        raise ValueError(
            f"Upstream failure with apiKey={secret_key} Bearer tok_abc123 "
            "https://user:pass@api.example/v1?api_key=xyz999 contact dev@example.com"
        )
    except ValueError as exc:
        report = build_incident_report(
            command="sync",
            exc=exc,
            version="0.1.2",
            extra_secrets=[secret_key],
            now=datetime(2026, 12, 7, 2, 30, 0, tzinfo=UTC),
        )

    serialized = json.dumps(report)
    assert secret_key not in serialized
    assert "tok_abc123" not in serialized
    assert "pass@" not in serialized
    assert "xyz999" not in serialized
    assert "dev@example.com" not in serialized
    assert report["service"] == "antenna"
    assert report["command"] == "sync"
    assert report["error_type"] == "ValueError"
    assert len(report["fingerprint"]) == 32
    assert len(serialized.encode("utf-8")) <= 16 * 1024
    assert "[REDACTED]" in scrub_text("token=my_secret_value_12345")


def test_upload_incident_best_effort_succeeds_and_swallows_errors(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    store = LocalFileObjectStore(tmp_path / "b2")
    report = {
        "schema_version": 1,
        "service": "antenna",
        "incident_id": "antenna-abcdef123456-1700000000",
        "occurred_at": "2026-12-07T02:30:00Z",
        "error_type": "KeyError",
        "error": "missing field",
    }
    key = upload_incident_best_effort(cfg, report, store=store)
    assert key == "incidents/2026/12/07/antenna-abcdef123456-1700000000.json"
    assert store.exists(key)
    assert store.get_json(key)["error_type"] == "KeyError"

    # Broken store must not raise.
    class _BrokenStore:
        def put_json(self, *args, **kwargs):
            raise RuntimeError("B2 unreachable")

    assert upload_incident_best_effort(cfg, report, store=_BrokenStore()) is None  # type: ignore[arg-type]


def test_dry_run_sync_and_replay_make_zero_remote_writes(tmp_path: Path) -> None:
    store = LocalFileObjectStore(tmp_path / "b2_remote")
    cfg = _make_cfg(tmp_path)

    # Seed minimal base tickers + stocks + funds so sync_daily runs full pipeline.
    stage = tmp_path / "seed"
    stage.mkdir()
    base_tickers = pd.DataFrame(
        [
            {
                **{c: "" for c in TICKER_COLUMNS},
                "table": "SEP",
                "permaticker": "1001",
                "ticker": "AAPL",
                "name": "APPLE INC",
                "exchange": "NASDAQ",
                "isdelisted": "N",
                "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193",
            },
            {
                **{c: "" for c in TICKER_COLUMNS},
                "table": "SFP",
                "permaticker": "2001",
                "ticker": "SPY",
                "name": "SPDR S&P 500",
                "exchange": "NYSEARCA",
                "isdelisted": "N",
            },
        ]
    )
    base_tickers.to_parquet(stage / "tickers.parquet", index=False)
    pd.DataFrame(
        [{"ticker": "AAPL", "date": date(2026, 10, 29), "open": 199.0, "high": 201.0, "low": 198.0, "close": 200.0, "volume": 40000.0, "closeadj": 200.0, "closeunadj": 200.0, "lastupdated": date(2026, 10, 29)}]
    ).to_parquet(stage / "stocks.parquet", index=False)
    pd.DataFrame(
        [{"ticker": "SPY", "date": date(2026, 10, 29), "open": 500.0, "high": 500.0, "low": 500.0, "close": 500.0, "volume": 80000.0, "closeadj": 500.0, "closeunadj": 500.0, "lastupdated": date(2026, 10, 29)}]
    ).to_parquet(stage / "funds.parquet", index=False)

    store.put_file("base/sharadar-20261029/tickers.parquet", stage / "tickers.parquet")
    store.put_file("base/sharadar-20261029/stocks/year=2026.parquet", stage / "stocks.parquet")
    store.put_file("base/sharadar-20261029/funds/year=2026.parquet", stage / "funds.parquet")

    before_keys = sorted(store.list_keys())

    # 1. Dry-run with missing session: executes full pipeline, writes 0 objects to underlying store.
    res = sync_daily(
        cfg,
        store=store,
        cache=EphemeralCache(cfg.cache_dir, min_free_bytes=1024),
        massive=_FakeMassive(),
        alpaca=_FakeAlpaca(),
        nasdaq=_FakeNasdaq(),
        sec=_FakeSec(),
        until_date="2026-10-30",
        dry_run=True,
    )
    assert res["status"] == "dry_run_ok"
    assert res["dry_run"] is True
    assert res["days_processed"] == 1
    assert res["dry_run_writes"] > 0
    assert sorted(store.list_keys()) == before_keys

    # 2. Seed manifest already caught up to 2026-10-30; replay_days=1 still exercises pipeline read-only.
    store.put_json(
        "manifest.json",
        {
            "schema_version": 1,
            "base_snapshot_id": cfg.base_snapshot_id,
            "base_cutoff_date": cfg.base_cutoff_date,
            "last_completed_date": "2026-10-30",
            "last_sec_sync_date": "2026-10-30",
            "updated_at": "2026-10-31T00:00:00Z",
            "silver_files": {},
            "last_run_stats": {},
        },
    )
    keys_with_manifest = sorted(store.list_keys())
    manifest_before = store.get_bytes("manifest.json")

    res_replay = sync_daily(
        cfg,
        store=store,
        cache=EphemeralCache(cfg.cache_dir, min_free_bytes=1024),
        massive=_FakeMassive(),
        alpaca=_FakeAlpaca(),
        nasdaq=_FakeNasdaq(),
        sec=_FakeSec(),
        until_date="2026-10-30",
        dry_run=True,
        replay_days=1,
    )
    assert res_replay["status"] == "dry_run_ok"
    assert res_replay["dates_processed"] == ["2026-10-30"]
    assert sorted(store.list_keys()) == keys_with_manifest
    assert store.get_bytes("manifest.json") == manifest_before


def test_readonly_dry_run_store_isolates_reads_writes_and_deletes(tmp_path: Path) -> None:
    inner = LocalFileObjectStore(tmp_path / "inner")
    inner.put_bytes("existing.txt", b"original")
    dry = ReadOnlyDryRunStore(inner)

    dry.put_bytes("new.txt", b"staged")
    assert dry.exists("new.txt")
    assert dry.get_bytes("new.txt") == b"staged"
    assert not inner.exists("new.txt")

    dry.delete("existing.txt")
    assert not dry.exists("existing.txt")
    assert inner.exists("existing.txt")


def test_cli_error_emits_redacted_structured_json(tmp_path: Path, monkeypatch, capsys) -> None:
    b2_file = tmp_path / "b2.json"
    b2_file.write_text(json.dumps({"application_key_id": "id123456", "application_key": "secret_b2_key_value"}), encoding="utf-8")
    b2_file.chmod(0o600)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "s3_endpoint": "https://s3.us-west-004.backblazeb2.com",
                "s3_region": "us-west-004",
                "s3_bucket": "test",
                "sec_user_agent": "AntennaTest/1.0 (test@example.com)",
                "b2_credentials_file": str(b2_file),
                "cache_dir": str(tmp_path / "cache"),
            }
        ),
        encoding="utf-8",
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("boom with secret_b2_key_value and Bearer leaked_tok_999")

    monkeypatch.setattr(cli, "sync_daily", _boom)
    monkeypatch.setattr(cli, "upload_incident_best_effort", lambda cfg, report: "incidents/2026/12/07/test.json")

    rc = cli.main(["--config", str(cfg_file), "sync"])
    assert rc == 1
    err = capsys.readouterr().err.strip()
    payload = json.loads(err)
    assert payload["status"] == "error"
    assert payload["event"] == "antenna_error"
    assert payload["incident_key"] == "incidents/2026/12/07/test.json"
    assert "secret_b2_key_value" not in err
    assert "leaked_tok_999" not in err
