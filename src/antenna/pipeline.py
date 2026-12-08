"""End-to-end Antenna pipeline orchestration: verify, sync (daily/catch-up), reconcile, status.

Designed to run inside a hardened systemd-timer container on rn with:
- Ephemeral local cache (rehydrates cleanly from B2 if wiped)
- Incremental catch-up across any number of missed NYSE trading sessions
- SHA-256 verified uploads + atomic last-step manifest.json publication
- Structured single-line JSON telemetry for Alloy/Loki/Grafana alerting
"""

from __future__ import annotations

import gzip
import json
from datetime import date, timedelta
from typing import Any

import duckdb
import pandas as pd
from botocore.exceptions import ClientError

from antenna.calendar_utils import latest_completed_session, trading_days_between
from antenna.collectors.alpaca import AlpacaActionsClient
from antenna.collectors.massive import MassiveClient
from antenna.collectors.nasdaq import NasdaqClient
from antenna.collectors.sec_edgar import SecEdgarClient
from antenna.config import (
    AppConfig,
    load_b2_credentials,
    load_provider_credentials,
)
from antenna.incident import ReadOnlyDryRunStore
from antenna.storage import (
    EphemeralCache,
    ObjectStore,
    S3ObjectStore,
    utc_iso,
)
from antenna.transforms.actions import (
    ACTION_SILVER_COLUMNS,
    detect_price_anomalies,
    reconcile_actions,
)
from antenna.transforms.adjustments import build_adjustment_factors
from antenna.transforms.daily import DAILY_COLUMNS, build_daily_metrics
from antenna.transforms.events import extract_events_from_submissions
from antenna.transforms.sf1 import SF1_COLUMNS, parse_companyfacts_to_sf1
from antenna.transforms.tickers import (
    build_cik_to_ticker_map,
    classify_symbol_tables,
    update_tickers_master,
)

MANIFEST_KEY = "manifest.json"
PRICE_SILVER_COLUMNS = [
    "ticker",
    "date",
    "open_unadj",
    "high_unadj",
    "low_unadj",
    "close_unadj",
    "volume_unadj",
    "vwap_unadj",
    "transactions",
    "asset_table",
    "lastupdated",
]


def verify_environment(cfg: AppConfig, *, check_b2_write: bool = True) -> dict[str, Any]:
    """Secret-safe live verification of B2, Massive, Alpaca, SEC EDGAR, and Nasdaq Trader."""
    b2_creds = load_b2_credentials(cfg.b2_credentials_file)
    prov_creds = load_provider_credentials(cfg.providers_credentials_file)
    store = S3ObjectStore(cfg, b2_creds)

    report: dict[str, Any] = {
        "checked_at": utc_iso(),
        "s3_endpoint": cfg.s3_endpoint,
        "s3_region": cfg.s3_region,
        "alpaca_paper_key": prov_creds.alpaca_is_paper,
        "checks": {},
    }

    # 1. B2 list + isolation + optional RW/delete probe
    existing_keys = store.list_keys()
    b2_res: dict[str, Any] = {"ok": True, "object_count": len(existing_keys)}
    if cfg.s3_bucket != "safeness":
        try:
            store.client.list_objects_v2(Bucket="safeness", MaxKeys=1)
            b2_res["safeness_isolated"] = False
        except ClientError as exc:
            b2_res["safeness_isolated"] = True
            b2_res["safeness_status"] = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    if check_b2_write:
        probe_key = "_antenna_verify_probe.txt"
        store.put_bytes(probe_key, b"antenna-probe-ok\n", verify_readback=True)
        store.delete(probe_key)
        b2_res["rw_delete_verified"] = True
    report["checks"]["b2"] = b2_res

    # 2. Massive
    with MassiveClient(
        prov_creds.massive_api_key,
        rate_per_min=cfg.massive_rate_per_min,
        timeout=cfg.http_timeout_sec,
    ) as massive:
        bars = massive.fetch_grouped_bars(cfg.base_cutoff_date, adjusted=False)
        report["checks"]["massive"] = {"ok": len(bars) > 5000, "grouped_rows": len(bars)}

    # 3. Alpaca
    with AlpacaActionsClient(
        prov_creds.alpaca_api_key_id,
        prov_creds.alpaca_api_secret_key,
        timeout=cfg.http_timeout_sec,
    ) as alpaca:
        ca = alpaca.fetch_actions("2026-10-28", cfg.base_cutoff_date)
        report["checks"]["alpaca"] = {
            "ok": True,
            "categories": {k: len(v) for k, v in ca.items()},
        }

    # 4. SEC EDGAR
    with SecEdgarClient(
        cfg.sec_user_agent,
        rate_per_sec=cfg.sec_rate_per_sec,
        timeout=cfg.http_timeout_sec,
    ) as sec:
        df_sec = sec.fetch_company_tickers_exchange()
        report["checks"]["sec_edgar"] = {"ok": len(df_sec) > 5000, "rows": len(df_sec)}

    # 5. Nasdaq Trader
    with NasdaqClient(timeout=cfg.http_timeout_sec) as nasdaq:
        symdir = nasdaq.fetch_symbol_directory()
        report["checks"]["nasdaq_trader"] = {"ok": len(symdir) > 5000, "symbols": len(symdir)}

    report["all_ok"] = all(c.get("ok") for c in report["checks"].values())
    return report


def _load_or_init_manifest(cfg: AppConfig, store: ObjectStore) -> dict[str, Any]:
    if store.exists(MANIFEST_KEY):
        return store.get_json(MANIFEST_KEY)
    return {
        "schema_version": 1,
        "base_snapshot_id": cfg.base_snapshot_id,
        "base_cutoff_date": cfg.base_cutoff_date,
        "last_completed_date": cfg.base_cutoff_date,
        "last_sec_sync_date": cfg.base_cutoff_date,
        "updated_at": utc_iso(),
        "silver_files": {},
        "last_run_stats": {},
    }


def _load_parquet_or_empty(
    store: ObjectStore,
    cache: EphemeralCache,
    rel_key: str,
    columns: list[str],
    expected_sha: str | None = None,
) -> pd.DataFrame:
    if not store.exists(rel_key):
        return pd.DataFrame(columns=columns)
    local = cache.ensure_cached(store, rel_key, expected_sha256=expected_sha)
    return pd.read_parquet(local)


def _write_and_upload_parquet(
    df: pd.DataFrame,
    rel_key: str,
    store: ObjectStore,
    cache: EphemeralCache,
    manifest: dict[str, Any],
) -> None:
    cache.check_free_space()
    local = cache.path_for(rel_key)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(local)
    info = store.put_file(rel_key, local, verify_readback=True)
    manifest.setdefault("silver_files", {})[rel_key] = {
        "bytes": info.size,
        "sha256": info.sha256,
        "rows": len(df),
        "updated_at": utc_iso(),
    }


def _load_base_cutoff_closes(
    cfg: AppConfig,
    store: ObjectStore,
    cache: EphemeralCache,
    *,
    lookback_days: int = 120,
) -> pd.DataFrame:
    """Load trailing unadjusted closes up to base_cutoff_date from base/ stocks & funds.

    Uses a 120-day lookback by default so both prior-session anomaly/adjustment lookups
    and SF1 MRQ/MRT reportperiod valuation lookups across the cutoff seam have exact prices.
    """
    cutoff = date.fromisoformat(cfg.base_cutoff_date)
    start_d = cutoff - timedelta(days=lookback_days)
    years = sorted({start_d.year, cutoff.year})
    frames: list[pd.DataFrame] = []
    for tbl in ("stocks", "funds"):
        for yr in years:
            key = f"base/{cfg.base_snapshot_id}/{tbl}/year={yr}.parquet"
            if not store.exists(key):
                continue
            local = cache.ensure_cached(store, key)
            con = duckdb.connect(":memory:")
            p_esc = str(local).replace("'", "''")
            sub = con.execute(
                f"""
                SELECT ticker, date, closeunadj AS close_unadj
                FROM read_parquet('{p_esc}')
                WHERE date >= DATE '{start_d.isoformat()}'
                  AND date <= DATE '{cutoff.isoformat()}'
                  AND closeunadj IS NOT NULL AND closeunadj > 0
                """
            ).df()
            con.close()
            if not sub.empty:
                frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "close_unadj"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    return out


def _load_base_sf1_art_recent(
    cfg: AppConfig,
    store: ObjectStore,
    cache: EphemeralCache,
) -> pd.DataFrame:
    """Load trailing 2 years of base/ SF1 ART rows for seamless DAILY ASOF join across cutoff."""
    yr = date.fromisoformat(cfg.base_cutoff_date).year
    frames: list[pd.DataFrame] = []
    for y in (yr - 1, yr):
        key = f"base/{cfg.base_snapshot_id}/fundamentals/year={y}.parquet"
        if not store.exists(key):
            continue
        local = cache.ensure_cached(store, key)
        con = duckdb.connect(":memory:")
        p_esc = str(local).replace("'", "''")
        sub = con.execute(
            f"""
            SELECT ticker, dimension, date, reportperiod, sharesbas, sharefactor,
                   debtusd, cashnequsd, ebitusd, ebitdausd, equityusd, netinccmnusd, revenueusd
            FROM read_parquet('{p_esc}')
            WHERE dimension = 'ART'
            """
        ).df()
        con.close()
        frames.append(sub)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def sync_daily(
    cfg: AppConfig,
    *,
    store: ObjectStore | None = None,
    cache: EphemeralCache | None = None,
    massive: MassiveClient | None = None,
    alpaca: AlpacaActionsClient | None = None,
    nasdaq: NasdaqClient | None = None,
    sec: SecEdgarClient | None = None,
    until_date: date | str | None = None,
    max_days: int | None = None,
    skip_sec: bool = False,
    force_refetch_bars: bool = False,
    dry_run: bool = False,
    replay_days: int = 0,
    progress_cb=None,
) -> dict[str, Any]:
    """Run incremental daily (or multi-day catch-up) sync from last watermark through target session."""
    if store is None:
        store = S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
    dry_store: ReadOnlyDryRunStore | None = None
    if dry_run:
        dry_store = ReadOnlyDryRunStore(store)
        store = dry_store
    if cache is None:
        cache = EphemeralCache(
            cfg.cache_dir,
            max_bytes=cfg.cache_max_bytes,
            min_free_bytes=cfg.min_free_bytes,
        )
    cache.check_free_space()

    manifest = _load_or_init_manifest(cfg, store)
    last_done = date.fromisoformat(manifest["last_completed_date"])
    target_end = (
        date.fromisoformat(until_date)
        if isinstance(until_date, str)
        else (until_date or latest_completed_session())
    )
    missing_days = trading_days_between(last_done + timedelta(days=1), target_end)
    if dry_run and not missing_days and replay_days > 0:
        cutoff = date.fromisoformat(cfg.base_cutoff_date)
        lookback_start = max(cutoff + timedelta(days=1), last_done - timedelta(days=max(14, replay_days * 4)))
        candidates = trading_days_between(lookback_start, last_done)
        missing_days = candidates[-replay_days:]
    if max_days is not None and len(missing_days) > max_days:
        missing_days = missing_days[:max_days]

    if not missing_days:
        return {
            "event": "antenna_sync",
            "status": "dry_run_up_to_date" if dry_run else "up_to_date",
            "dry_run": dry_run,
            "last_completed_date": last_done.isoformat(),
            "target_date": target_end.isoformat(),
            "days_processed": 0,
        }

    created_clients: list[Any] = []
    prov_creds = (
        load_provider_credentials(cfg.providers_credentials_file)
        if (massive is None or alpaca is None)
        else None
    )
    if massive is None:
        massive_c = MassiveClient(
            prov_creds.massive_api_key,  # type: ignore[union-attr]
            rate_per_min=cfg.massive_rate_per_min,
            timeout=cfg.http_timeout_sec,
        )
        created_clients.append(massive_c)
    else:
        massive_c = massive
    if alpaca is None:
        alpaca_c = AlpacaActionsClient(
            prov_creds.alpaca_api_key_id,  # type: ignore[union-attr]
            prov_creds.alpaca_api_secret_key,  # type: ignore[union-attr]
            timeout=cfg.http_timeout_sec,
        )
        created_clients.append(alpaca_c)
    else:
        alpaca_c = alpaca
    if nasdaq is None:
        nasdaq_c = NasdaqClient(timeout=cfg.http_timeout_sec)
        created_clients.append(nasdaq_c)
    else:
        nasdaq_c = nasdaq
    if sec is None:
        # Date-scoped ephemeral SEC cache: always fresh across days, resumable within same target date
        sec_c = SecEdgarClient(
            cfg.sec_user_agent,
            cache_dir=cache.path_for(f"sec_ephemeral/{missing_days[-1].isoformat()}"),
            rate_per_sec=cfg.sec_rate_per_sec,
            timeout=cfg.http_timeout_sec,
        )
        created_clients.append(sec_c)
    else:
        sec_c = sec

    try:
        # 1. Hydrate tickers master (silver/tickers.parquet, falling back to base/tickers.parquet)
        silver_files = manifest.get("silver_files") or {}
        if store.exists("silver/tickers.parquet"):
            tickers_df = _load_parquet_or_empty(
                store,
                cache,
                "silver/tickers.parquet",
                [],
                expected_sha=(silver_files.get("silver/tickers.parquet") or {}).get("sha256"),
            )
        else:
            base_t_key = f"base/{cfg.base_snapshot_id}/tickers.parquet"
            tickers_df = _load_parquet_or_empty(store, cache, base_t_key, [])

        # Fetch fresh Nasdaq Trader directory & SEC ticker directory once for the run
        if progress_cb:
            progress_cb(f"syncing {len(missing_days)} trading session(s): {missing_days[0]}..{missing_days[-1]}")
        symdir_df = nasdaq_c.fetch_symbol_directory(observed_date=missing_days[-1])
        sec_ex_df = sec_c.fetch_company_tickers_exchange()

        # Archive today's symdir snapshot in Bronze
        symdir_key = f"bronze/symdir/year={missing_days[-1].year}/date={missing_days[-1].isoformat()}.parquet"
        symdir_local = cache.path_for(symdir_key)
        symdir_local.parent.mkdir(parents=True, exist_ok=True)
        symdir_df.to_parquet(symdir_local, index=False, compression="zstd")
        store.put_file(symdir_key, symdir_local, verify_readback=True)

        # 2. Fetch Massive grouped bars for every missing trading day (reusing persisted Bronze on retry)
        sep_set, sfp_set = classify_symbol_tables(tickers_df, symdir_df)
        new_bar_frames: list[pd.DataFrame] = []
        all_traded: set[str] = set()
        bronze_bars_reused = 0
        for day in missing_days:
            b_key = f"bronze/bars/year={day.year}/date={day.isoformat()}.parquet"
            if not force_refetch_bars and store.exists(b_key):
                if progress_cb:
                    progress_cb(f"reusing persisted bronze bars for {day}")
                b_local = cache.ensure_cached(store, b_key)
                bars = pd.read_parquet(b_local)
                bars["date"] = pd.to_datetime(bars["date"]).dt.date
                bronze_bars_reused += 1
            else:
                if progress_cb:
                    progress_cb(f"fetching grouped bars for {day}")
                bars = massive_c.fetch_grouped_bars(day, adjusted=False)
                if bars.empty:
                    raise RuntimeError(f"Massive returned 0 grouped bars for trading session {day}")
                bars["date"] = pd.to_datetime(bars["date"]).dt.date
                # Save immutable Bronze daily parquet
                b_local = cache.path_for(b_key)
                b_local.parent.mkdir(parents=True, exist_ok=True)
                bars.to_parquet(b_local, index=False, compression="zstd")
                store.put_file(b_key, b_local, verify_readback=True)

            bars = bars.copy()
            bars["asset_table"] = bars["ticker"].map(
                lambda t: "SFP" if t in sfp_set else "SEP"
            )
            bars["lastupdated"] = missing_days[-1]
            new_bar_frames.append(bars[PRICE_SILVER_COLUMNS])
            all_traded |= set(bars["ticker"].tolist())

        # Update tickers master & capture listing/delisting/exchange diffs
        tickers_df, symdir_actions = update_tickers_master(
            tickers_df,
            observed_date=missing_days[-1],
            symdir_df=symdir_df,
            sec_exchange_df=sec_ex_df,
            traded_tickers=all_traded,
        )
        # Refresh asset_table assignment after ticker update
        sep_set, sfp_set = classify_symbol_tables(tickers_df, symdir_df)

        # 3. Fetch corporate actions (look back 5 days to catch late-posted dividends/splits)
        act_start = max(
            date.fromisoformat(cfg.base_cutoff_date) + timedelta(days=1),
            missing_days[0] - timedelta(days=5),
        )
        act_end = missing_days[-1]
        act_bronze_key = f"bronze/actions/year={act_end.year}/date={act_end.isoformat()}.json.gz"
        reused_actions = False
        if not force_refetch_bars and store.exists(act_bronze_key):
            try:
                raw_prev = json.loads(gzip.decompress(store.get_bytes(act_bronze_key)))
                if raw_prev.get("window") == [act_start.isoformat(), act_end.isoformat()]:
                    m_splits = raw_prev.get("massive_splits") or []
                    m_divs = raw_prev.get("massive_dividends") or []
                    a_ca = raw_prev.get("alpaca") or {}
                    reused_actions = True
                    if progress_cb:
                        progress_cb(f"reusing persisted bronze actions {act_start}..{act_end}")
            except Exception:
                reused_actions = False

        if not reused_actions:
            if progress_cb:
                progress_cb(f"fetching corporate actions {act_start}..{act_end}")
            m_splits = massive_c.fetch_splits(act_start, act_end)
            m_divs = massive_c.fetch_dividends(act_start, act_end)
            a_ca = alpaca_c.fetch_actions(act_start, act_end)

            # Save raw Bronze actions JSON.gz
            raw_act_blob = gzip.compress(
                json.dumps(
                    {
                        "window": [act_start.isoformat(), act_end.isoformat()],
                        "massive_splits": m_splits,
                        "massive_dividends": m_divs,
                        "alpaca": a_ca,
                    }
                ).encode("utf-8")
            )
            store.put_bytes(act_bronze_key, raw_act_blob, verify_readback=True)

        existing_actions = _load_parquet_or_empty(
            store,
            cache,
            "silver/actions_ext.parquet",
            ACTION_SILVER_COLUMNS,
            expected_sha=(silver_files.get("silver/actions_ext.parquet") or {}).get("sha256"),
        )
        # Optional manual override file in object storage
        manual_overrides = None
        if store.exists("overrides/actions_manual.csv"):
            import io

            manual_overrides = pd.read_csv(io.BytesIO(store.get_bytes("overrides/actions_manual.csv")))

        name_lookup = dict(zip(tickers_df["ticker"], tickers_df["name"], strict=False))
        rec_actions = reconcile_actions(
            existing_actions,
            massive_splits=m_splits,
            massive_divs=m_divs,
            alpaca_ca=a_ca,
            symdir_actions=symdir_actions,
            manual_overrides=manual_overrides,
            name_lookup=name_lookup,
        )
        # Keep Silver actions aligned with US exchange-listed universe (dropping mutual-fund/OTC noise
        # while retaining 100% of raw provider payloads in Bronze).
        known_universe = set(tickers_df["ticker"].astype(str)) | all_traded
        actions_ext_df = rec_actions.actions_df
        if not actions_ext_df.empty and known_universe:
            actions_ext_df = actions_ext_df[
                actions_ext_df["ticker"].isin(known_universe)
                | actions_ext_df["contraticker"].isin(known_universe)
            ].reset_index(drop=True)

        # 4. Update year-partitioned silver/prices_unadj & detect anomalies
        new_prices_all = pd.concat(new_bar_frames, ignore_index=True)
        new_prices_all["date"] = pd.to_datetime(new_prices_all["date"]).dt.date
        new_prices_all["asset_table"] = new_prices_all["ticker"].map(
            lambda t: "SFP" if t in sfp_set else "SEP"
        )
        touched_years = sorted({d.year for d in missing_days})
        year_price_dfs: dict[int, pd.DataFrame] = {}
        for yr in touched_years:
            p_key = f"silver/prices_unadj/year={yr}.parquet"
            old_yr = _load_parquet_or_empty(
                store,
                cache,
                p_key,
                PRICE_SILVER_COLUMNS,
                expected_sha=(silver_files.get(p_key) or {}).get("sha256"),
            )
            add_yr = new_prices_all[pd.to_datetime(new_prices_all["date"]).dt.year == yr]
            comb = add_yr.copy() if old_yr.empty else pd.concat([old_yr, add_yr], ignore_index=True)
            comb["date"] = pd.to_datetime(comb["date"]).dt.date
            comb = comb.drop_duplicates(subset=["ticker", "date"], keep="last").sort_values(["ticker", "date"]).reset_index(drop=True)
            year_price_dfs[yr] = comb

        # Build prior-close panel for adjustment factor calculation + anomaly detection + SF1 pricing
        base_cutoff_px = _load_base_cutoff_closes(cfg, store, cache)
        all_ext_px_frames = [base_cutoff_px] + [
            df[["ticker", "date", "close_unadj"]] for df in year_price_dfs.values()
        ]
        # Also include earlier extension years if multiple years exist
        for yr_key in sorted(silver_files):
            if yr_key.startswith("silver/prices_unadj/year=") and not any(
                yr_key.endswith(f"={y}.parquet") for y in touched_years
            ):
                prev_yr_df = _load_parquet_or_empty(
                    store, cache, yr_key, PRICE_SILVER_COLUMNS, expected_sha=silver_files[yr_key].get("sha256")
                )
                all_ext_px_frames.append(prev_yr_df[["ticker", "date", "close_unadj"]])
        all_unadj_closes = pd.concat(all_ext_px_frames, ignore_index=True)
        all_unadj_closes["date"] = pd.to_datetime(all_unadj_closes["date"]).dt.date

        # Anomaly check + bounded Nasdaq dividend cross-check for extreme unexplained ETF drops!
        if progress_cb:
            progress_cb(f"checking price anomalies & building adjustment factors across {len(missing_days)} sessions")
        anomalies: list[dict[str, Any]] = [
            d for d in rec_actions.discrepancies if d.get("ticker") in known_universe
        ]
        nasdaq_extra_divs: dict[str, dict[str, float]] = {}
        nasdaq_div_cache: dict[str, dict[str, float]] = {}
        nasdaq_checks_used = 0
        for day in missing_days:
            day_bars = new_prices_all[new_prices_all["date"] == day]
            prev_sub = all_unadj_closes[all_unadj_closes["date"] < day]
            if not prev_sub.empty:
                prev_latest = (
                    prev_sub.sort_values("date")
                    .drop_duplicates("ticker", keep="last")
                )
                act_day = (
                    actions_ext_df[actions_ext_df["date"] == day]
                    if not actions_ext_df.empty
                    else actions_ext_df
                )
                day_anoms = detect_price_anomalies(
                    prev_latest, day_bars, act_day, etf_tickers=sfp_set
                )
                # Auto cross-check Nasdaq dividend API for extreme unexplained ETF drops (<= -22%)
                remaining_anoms = []
                for an in day_anoms:
                    t_sym = an["ticker"]
                    if t_sym in sfp_set and an["pct_move"] <= -22.0:
                        if t_sym not in nasdaq_div_cache and nasdaq_checks_used < 20:
                            nasdaq_div_cache[t_sym] = nasdaq_c.fetch_dividends(t_sym, is_etf=True)
                            nasdaq_checks_used += 1
                        nq_d = nasdaq_div_cache.get(t_sym, {})
                        if day.isoformat() in nq_d:
                            nasdaq_extra_divs.setdefault(t_sym, {})[day.isoformat()] = nq_d[day.isoformat()]
                            continue
                    remaining_anoms.append(an)
                anomalies.extend(remaining_anoms)

        if nasdaq_extra_divs:
            rec_actions = reconcile_actions(
                actions_ext_df,
                nasdaq_divs=nasdaq_extra_divs,
                manual_overrides=manual_overrides,
                name_lookup=name_lookup,
            )
            actions_ext_df = rec_actions.actions_df

        # 5. Recompute cumulative adjustment_factors.parquet
        factors_df = build_adjustment_factors(
            actions_ext_df,
            all_unadj_closes,
            base_cutoff_date=cfg.base_cutoff_date,
        )

        # 6. Incremental SEC EDGAR sync (EVENTS + Option A US Domestic SF1)
        sec_events_added = 0
        sec_sf1_added = 0
        sec_ciks_fetched = 0
        sec_ciks_errors = 0
        if not skip_sec:
            sec_since = date.fromisoformat(manifest.get("last_sec_sync_date", cfg.base_cutoff_date))
            # 1-day overlap catches late-evening EDGAR index postings
            sec_start = max(
                date.fromisoformat(cfg.base_cutoff_date) + timedelta(days=1),
                sec_since - timedelta(days=1),
            )
            if progress_cb:
                progress_cb(f"scanning SEC master.idx {sec_start}..{missing_days[-1]}")
            delta = sec_c.fetch_master_idx_delta(sec_start, missing_days[-1])
            cik_to_ticker = build_cik_to_ticker_map(tickers_df, sec_ex_df)

            # Pre-index unadjusted close series map once for O(1) SF1 price lookup
            px_lookup_df = all_unadj_closes.copy()
            px_lookup_df["date"] = pd.to_datetime(px_lookup_df["date"])
            px_by_ticker = {
                str(t): grp.drop_duplicates("date").set_index("date")["close_unadj"].sort_index()
                for t, grp in px_lookup_df.groupby("ticker", sort=False)
            }

            ev_new_frames: list[pd.DataFrame] = []
            sf1_new_frames: list[pd.DataFrame] = []

            target_ciks = sorted((delta.fundamental_ciks | delta.event_ciks) & set(cik_to_ticker.keys()))
            if progress_cb:
                progress_cb(f"fetching SEC filings for {len(target_ciks)} active domestic CIKs")

            for idx_cik, cik in enumerate(target_ciks, start=1):
                ticker = cik_to_ticker[cik]
                sec_ciks_fetched += 1
                if progress_cb and (idx_cik % 250 == 0 or idx_cik == len(target_ciks)):
                    progress_cb(f"SEC progress: {idx_cik}/{len(target_ciks)} CIKs (events={len(ev_new_frames)}, sf1={len(sf1_new_frames)})")
                try:
                    sub = sec_c.fetch_submissions(
                        cik,
                        use_cache=True,
                        force=False,
                        history_since=sec_start.isoformat(),
                    )
                except Exception:
                    sec_ciks_errors += 1
                    if sec_ciks_errors > max(20, int(0.05 * max(len(target_ciks), 1))):
                        raise
                    continue
                if sub and cik in delta.event_ciks:
                    ev_df = extract_events_from_submissions(
                        ticker,
                        sub,
                        start_date=sec_start.isoformat(),
                        end_date=missing_days[-1].isoformat(),
                    )
                    if not ev_df.empty:
                        ev_new_frames.append(ev_df)

                if cik in delta.fundamental_ciks:
                    # Only parse US domestic 10-K/10-Q operating companies (Option A!)
                    recent_forms = ((sub or {}).get("filings") or {}).get("recent", {}).get("form", [])[:200]
                    is_foreign = any(f in ("20-F", "40-F", "6-K") for f in recent_forms)
                    if is_foreign:
                        continue
                    try:
                        cf = sec_c.fetch_companyfacts(cik, use_cache=True, force=False)
                    except Exception:
                        sec_ciks_errors += 1
                        if sec_ciks_errors > max(20, int(0.05 * max(len(target_ciks), 1))):
                            raise
                        continue
                    if cf:
                        parsed = parse_companyfacts_to_sf1(
                            ticker,
                            cf,
                            min_filed_date=sec_start.isoformat(),
                            max_date=missing_days[-1].isoformat(),
                            price_series=px_by_ticker.get(ticker),
                            lastupdated=missing_days[-1],
                        )
                        if not parsed.empty:
                            sf1_new_frames.append(parsed)

            # Merge & upload touched year partitions of silver/events
            if ev_new_frames:
                ev_all_new = pd.concat(ev_new_frames, ignore_index=True)
                sec_events_added = len(ev_all_new)
                for yr in sorted(pd.to_datetime(ev_all_new["date"]).dt.year.unique()):
                    e_key = f"silver/events/year={int(yr)}.parquet"
                    old_e = _load_parquet_or_empty(
                        store, cache, e_key, ["ticker", "date", "eventcodes"],
                        expected_sha=(silver_files.get(e_key) or {}).get("sha256"),
                    )
                    add_e = ev_all_new[pd.to_datetime(ev_all_new["date"]).dt.year == int(yr)]
                    comb_e = add_e.copy() if old_e.empty else pd.concat([old_e, add_e], ignore_index=True)
                    comb_e["date"] = pd.to_datetime(comb_e["date"]).dt.date
                    comb_e = comb_e.drop_duplicates(subset=["ticker", "date"], keep="last").sort_values(["ticker", "date"]).reset_index(drop=True)
                    _write_and_upload_parquet(comb_e, e_key, store, cache, manifest)

            # Merge & upload touched year partitions of silver/fundamentals
            if sf1_new_frames:
                sf1_all_new = pd.concat(sf1_new_frames, ignore_index=True)
                sec_sf1_added = len(sf1_all_new)
                for yr in sorted(pd.to_datetime(sf1_all_new["date"]).dt.year.unique()):
                    f_key = f"silver/fundamentals/year={int(yr)}.parquet"
                    old_f = _load_parquet_or_empty(
                        store, cache, f_key, SF1_COLUMNS,
                        expected_sha=(silver_files.get(f_key) or {}).get("sha256"),
                    )
                    add_f = sf1_all_new[pd.to_datetime(sf1_all_new["date"]).dt.year == int(yr)]
                    comb_f = add_f.copy() if old_f.empty else pd.concat([old_f, add_f], ignore_index=True)
                    comb_f["date"] = pd.to_datetime(comb_f["date"]).dt.date
                    comb_f = comb_f.drop_duplicates(
                        subset=["ticker", "dimension", "date", "reportperiod"], keep="last"
                    ).sort_values(["ticker", "dimension", "date"]).reset_index(drop=True)
                    _write_and_upload_parquet(comb_f, f_key, store, cache, manifest)

            manifest["last_sec_sync_date"] = missing_days[-1].isoformat()

        # 7. Upload updated Silver prices, actions, adjustment_factors, tickers
        for yr, df_yr in year_price_dfs.items():
            _write_and_upload_parquet(df_yr, f"silver/prices_unadj/year={yr}.parquet", store, cache, manifest)
        _write_and_upload_parquet(actions_ext_df, "silver/actions_ext.parquet", store, cache, manifest)
        _write_and_upload_parquet(factors_df, "silver/adjustment_factors.parquet", store, cache, manifest)
        _write_and_upload_parquet(tickers_df, "silver/tickers.parquet", store, cache, manifest)

        # 8. Recompute silver/daily for touched years using base recent ART + silver ART
        art_frames = [_load_base_sf1_art_recent(cfg, store, cache)]
        for f_key in sorted(manifest.get("silver_files") or {}):
            if f_key.startswith("silver/fundamentals/year="):
                f_df = _load_parquet_or_empty(
                    store, cache, f_key, SF1_COLUMNS,
                    expected_sha=manifest["silver_files"][f_key].get("sha256"),
                )
                art_frames.append(f_df[f_df["dimension"] == "ART"])
        art_all = pd.concat([f for f in art_frames if not f.empty], ignore_index=True) if any(not f.empty for f in art_frames) else pd.DataFrame()

        if not art_all.empty:
            for yr, df_yr in year_price_dfs.items():
                sep_yr = df_yr[df_yr["asset_table"] == "SEP"][["ticker", "date", "close_unadj"]].rename(
                    columns={"close_unadj": "close"}
                )
                daily_yr = build_daily_metrics(
                    sep_yr,
                    art_all,
                    adjustment_factors=factors_df,
                    base_cutoff_date=cfg.base_cutoff_date,
                    lastupdated=missing_days[-1],
                )
                if not daily_yr.empty:
                    _write_and_upload_parquet(
                        daily_yr[DAILY_COLUMNS],
                        f"silver/daily/year={yr}.parquet",
                        store,
                        cache,
                        manifest,
                    )

        # 9. Upload anomaly audit report
        anom_key = f"silver/audit/anomalies/{missing_days[-1].isoformat()}.json"
        store.put_json(
            anom_key,
            {
                "generated_at": utc_iso(),
                "dates_processed": [d.isoformat() for d in missing_days],
                "anomaly_count": len(anomalies),
                "anomalies": anomalies,
            },
            verify_readback=True,
        )

        # 10. Commit atomic manifest.json LAST
        stats = {
            "event": "antenna_sync",
            "status": "dry_run_ok" if dry_run else "ok",
            "dry_run": dry_run,
            "dates_processed": [d.isoformat() for d in missing_days],
            "days_processed": len(missing_days),
            "bronze_bars_reused": bronze_bars_reused,
            "last_completed_date": missing_days[-1].isoformat(),
            "bars_added": len(new_prices_all),
            "actions_ext_rows": len(actions_ext_df),
            "adjustment_factor_rows": len(factors_df),
            "sec_ciks_fetched": sec_ciks_fetched,
            "sec_ciks_errors": sec_ciks_errors,
            "sec_events_added": sec_events_added,
            "sec_sf1_added": sec_sf1_added,
            "anomaly_count": len(anomalies),
            "cache_evicted": cache.enforce_budget(),
            "completed_at": utc_iso(),
        }
        if dry_store is not None:
            stats["dry_run_writes"] = len(dry_store.recorded_writes)
        manifest["last_completed_date"] = missing_days[-1].isoformat()
        manifest["updated_at"] = utc_iso()
        manifest["last_run_stats"] = stats
        store.put_json(MANIFEST_KEY, manifest, verify_readback=True)
        return stats
    finally:
        for client in created_clients:
            client.close()


def reconcile_weekly(
    cfg: AppConfig,
    *,
    lookback_days: int = 14,
    store: ObjectStore | None = None,
    cache: EphemeralCache | None = None,
) -> dict[str, Any]:
    """Weekly reconciliation: re-check trailing actions, rebuild adjustment_factors, audit manifest."""
    if store is None:
        store = S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
    if cache is None:
        cache = EphemeralCache(
            cfg.cache_dir,
            max_bytes=cfg.cache_max_bytes,
            min_free_bytes=cfg.min_free_bytes,
        )
    if not store.exists(MANIFEST_KEY):
        return {"event": "antenna_reconcile", "status": "no_manifest"}

    manifest = store.get_json(MANIFEST_KEY)
    last_done = date.fromisoformat(manifest["last_completed_date"])
    cutoff = date.fromisoformat(cfg.base_cutoff_date)
    start_d = max(cutoff + timedelta(days=1), last_done - timedelta(days=lookback_days))

    # 1. Verify all referenced Silver objects exist remotely
    missing_remote = [
        key for key in (manifest.get("silver_files") or {}) if not store.exists(key)
    ]
    if missing_remote:
        raise RuntimeError(f"Manifest integrity failure: missing remote keys {missing_remote}")

    # 2. Re-fetch trailing corporate actions to catch any late revisions
    prov_creds = load_provider_credentials(cfg.providers_credentials_file)
    with (
        MassiveClient(prov_creds.massive_api_key, rate_per_min=cfg.massive_rate_per_min) as massive,
        AlpacaActionsClient(prov_creds.alpaca_api_key_id, prov_creds.alpaca_api_secret_key) as alpaca,
    ):
        m_splits = massive.fetch_splits(start_d, last_done)
        m_divs = massive.fetch_dividends(start_d, last_done)
        a_ca = alpaca.fetch_actions(start_d, last_done)

    silver_files = manifest.get("silver_files") or {}
    existing_actions = _load_parquet_or_empty(
        store, cache, "silver/actions_ext.parquet", ACTION_SILVER_COLUMNS,
        expected_sha=(silver_files.get("silver/actions_ext.parquet") or {}).get("sha256"),
    )
    tickers_df = _load_parquet_or_empty(
        store, cache, "silver/tickers.parquet", [],
        expected_sha=(silver_files.get("silver/tickers.parquet") or {}).get("sha256"),
    )
    name_lookup = (
        dict(zip(tickers_df["ticker"], tickers_df["name"], strict=False))
        if not tickers_df.empty and "ticker" in tickers_df.columns and "name" in tickers_df.columns
        else None
    )
    manual_overrides = None
    if store.exists("overrides/actions_manual.csv"):
        import io

        manual_overrides = pd.read_csv(io.BytesIO(store.get_bytes("overrides/actions_manual.csv")))

    rec = reconcile_actions(
        existing_actions,
        massive_splits=m_splits,
        massive_divs=m_divs,
        alpaca_ca=a_ca,
        manual_overrides=manual_overrides,
        name_lookup=name_lookup,
    )
    base_px = _load_base_cutoff_closes(cfg, store, cache)
    px_frames = [base_px]
    for k, meta in sorted(silver_files.items()):
        if k.startswith("silver/prices_unadj/year="):
            df_p = _load_parquet_or_empty(store, cache, k, PRICE_SILVER_COLUMNS, expected_sha=meta.get("sha256"))
            px_frames.append(df_p[["ticker", "date", "close_unadj"]])
    all_px = pd.concat(px_frames, ignore_index=True)
    all_px["date"] = pd.to_datetime(all_px["date"]).dt.date

    actions_df = rec.actions_df
    known_universe = (
        (set(tickers_df["ticker"].astype(str)) if not tickers_df.empty else set())
        | set(all_px["ticker"].astype(str))
    )
    if not actions_df.empty and known_universe:
        actions_df = actions_df[
            actions_df["ticker"].isin(known_universe)
            | actions_df["contraticker"].isin(known_universe)
        ].reset_index(drop=True)

    factors_df = build_adjustment_factors(actions_df, all_px, base_cutoff_date=cfg.base_cutoff_date)

    _write_and_upload_parquet(actions_df, "silver/actions_ext.parquet", store, cache, manifest)
    _write_and_upload_parquet(factors_df, "silver/adjustment_factors.parquet", store, cache, manifest)

    report = {
        "event": "antenna_reconcile",
        "status": "ok",
        "checked_at": utc_iso(),
        "window": [start_d.isoformat(), last_done.isoformat()],
        "silver_files_verified": len(silver_files),
        "actions_rows": len(actions_df),
        "factor_rows": len(factors_df),
        "discrepancies": len([d for d in rec.discrepancies if d.get("ticker") in known_universe]),
    }
    manifest["updated_at"] = utc_iso()
    manifest["last_reconcile"] = report
    store.put_json(MANIFEST_KEY, manifest, verify_readback=True)
    return report
