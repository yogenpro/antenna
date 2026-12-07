"""Quantitative overlap calibration harness comparing Antenna's free collectors & transforms
directly against a sealed Sharadar historical snapshot (e.g. 2024-01-01 -> 2026-10-29).
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from antenna.collectors.alpaca import AlpacaActionsClient
from antenna.collectors.massive import MassiveClient
from antenna.collectors.sec_edgar import SecEdgarClient
from antenna.transforms.actions import reconcile_actions
from antenna.transforms.events import extract_events_from_submissions
from antenna.transforms.sf1 import parse_companyfacts_to_sf1
from antenna.transforms.tickers import extract_cik_from_secfilings


def _load_sharadar_csv_filtered(
    raw_sealed_dir: Path,
    table: str,
    sql_where: str,
) -> pd.DataFrame:
    zip_path = raw_sealed_dir / table / "archive.zip"
    with zipfile.ZipFile(zip_path) as zf:
        member = [m for m in zf.infolist() if m.filename.lower().endswith(".csv")][0]
        # Extract just this table to temp only for large tables, or stream directly for small ones
        if member.file_size < 100 * 1024 * 1024:
            with zf.open(member) as f:
                df = pd.read_csv(f, low_memory=False)
            con = duckdb.connect(":memory:")
            con.register("t", df)
            res = con.execute(f"SELECT * FROM t WHERE {sql_where}").df()
            con.close()
            return res

    # For large tables (stocks, funds, fundamentals, daily), stream-filter with csv.DictReader
    # only if caller passes a Python predicate; here use DuckDB via temp extract
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"cal-{table}-") as tmp_s:
        csv_p = Path(tmp_s) / f"{table}.csv"
        with zipfile.ZipFile(zip_path) as zf, zf.open(member) as src, csv_p.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        con = duckdb.connect(":memory:")
        p_esc = str(csv_p).replace("'", "''")
        res = con.execute(
            f"SELECT * FROM read_csv('{p_esc}', header=true, sample_size=200000, nullstr='') WHERE {sql_where}"
        ).df()
        con.close()
        return res


def calibrate_prices_on_date(
    raw_sealed_dir: Path,
    massive: MassiveClient,
    test_date: str = "2026-10-29",
) -> dict[str, Any]:
    """Compare 1 Massive grouped daily call (adjusted=false) vs Sharadar SEP & SFP on test_date."""
    m_df = massive.fetch_grouped_bars(test_date, adjusted=False)
    sep = _load_sharadar_csv_filtered(raw_sealed_dir, "stocks", f"CAST(date AS VARCHAR) = '{test_date}'")
    sfp = _load_sharadar_csv_filtered(raw_sealed_dir, "funds", f"CAST(date AS VARCHAR) = '{test_date}'")

    results: dict[str, Any] = {"test_date": test_date, "massive_total_rows": len(m_df)}
    for label, s_df in (("stocks_SEP", sep), ("funds_SFP", sfp)):
        s_df = s_df.copy()
        s_df["ticker"] = s_df["ticker"].astype(str).str.strip().str.upper()
        s_df["closeunadj"] = pd.to_numeric(s_df["closeunadj"], errors="coerce")
        s_df["volume"] = pd.to_numeric(s_df["volume"], errors="coerce")

        merged = s_df.merge(m_df, on="ticker", how="left", suffixes=("_sh", "_ma"))
        matched = merged[merged["close_unadj"].notna() & (merged["closeunadj"] > 0)].copy()
        rel_px = (matched["close_unadj"] - matched["closeunadj"]).abs() / matched["closeunadj"]
        vol_ok = matched[(matched["volume"] > 0) & (matched["volume_unadj"] > 0)]
        vol_ratio = vol_ok["volume_unadj"] / vol_ok["volume"]

        results[label] = {
            "sharadar_rows": len(s_df),
            "matched_rows": len(matched),
            "match_rate_pct": round(100.0 * len(matched) / max(1, len(s_df)), 2),
            "exact_penny_match_pct": round(100.0 * float((rel_px <= 1e-4).mean()), 2) if len(rel_px) else 0.0,
            "within_10bp_pct": round(100.0 * float((rel_px <= 1e-3).mean()), 2) if len(rel_px) else 0.0,
            "median_abs_px_err_bp": round(float(rel_px.median()) * 10000.0, 3) if len(rel_px) else None,
            "p95_abs_px_err_bp": round(float(rel_px.quantile(0.95)) * 10000.0, 3) if len(rel_px) else None,
            "median_volume_ratio": round(float(vol_ratio.median()), 4) if len(vol_ratio) else None,
            "unmatched_sample": sorted(merged.loc[merged["close_unadj"].isna(), "ticker"].tolist())[:10],
        }
    return results


def calibrate_actions_window(
    raw_sealed_dir: Path,
    massive: MassiveClient,
    alpaca: AlpacaActionsClient,
    *,
    start_date: str = "2026-10-01",
    end_date: str = "2026-10-29",
) -> dict[str, Any]:
    """Compare reconciled Massive + Alpaca splits/dividends vs Sharadar actions over an overlap month."""
    m_splits = massive.fetch_splits(start_date, end_date)
    m_divs = massive.fetch_dividends(start_date, end_date)
    a_ca = alpaca.fetch_actions(start_date, end_date)
    rec = reconcile_actions(None, massive_splits=m_splits, massive_divs=m_divs, alpaca_ca=a_ca)
    ours = rec.actions_df.copy()
    ours["date_s"] = pd.to_datetime(ours["date"]).dt.strftime("%Y-%m-%d")

    sh = _load_sharadar_csv_filtered(
        raw_sealed_dir,
        "actions",
        f"CAST(date AS VARCHAR) >= '{start_date}' AND CAST(date AS VARCHAR) <= '{end_date}'",
    )
    sh["date_s"] = pd.to_datetime(sh["date"]).dt.strftime("%Y-%m-%d")
    sh["ticker"] = sh["ticker"].astype(str).str.strip().str.upper()
    sh["value"] = pd.to_numeric(sh["value"], errors="coerce")

    summary: dict[str, Any] = {
        "window": [start_date, end_date],
        "discrepancies": len(rec.discrepancies),
    }
    for act_type in ("split", "dividend"):
        s_sub = sh[sh["action"] == act_type].drop_duplicates(["ticker", "date_s"])
        o_sub = ours[ours["action"] == act_type].drop_duplicates(["ticker", "date_s"])
        s_keys = set(zip(s_sub["ticker"], s_sub["date_s"], strict=True))
        o_keys = set(zip(o_sub["ticker"], o_sub["date_s"], strict=True))
        hit = s_keys & o_keys
        joined = s_sub.merge(o_sub, on=["ticker", "date_s"], how="inner")
        if not joined.empty:
            valid = joined[(joined["value"] > 0) & (joined["value_unadj"] > 0)]
            rel = (valid["value_unadj"] - valid["value"]).abs() / valid["value"]
            exact_pct = round(100.0 * float((rel <= 0.01).mean()), 2) if len(rel) else 0.0
            med_err = round(float(rel.median()) * 100.0, 4) if len(rel) else None
        else:
            exact_pct, med_err = 0.0, None
        summary[act_type] = {
            "sharadar_count": len(s_keys),
            "ours_count": len(o_keys),
            "matched": len(hit),
            "recall_pct": round(100.0 * len(hit) / max(1, len(s_keys)), 2),
            "value_within_1pct": exact_pct,
            "median_value_err_pct": med_err,
            "missed_sample": sorted(list(s_keys - o_keys))[:10],
        }
    return summary


def calibrate_sec_events_and_sf1(
    raw_sealed_dir: Path,
    sec: SecEdgarClient,
    *,
    sample_tickers: tuple[str, ...] = (
        "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "BRK.B", "JPM", "BAC", "GS",
        "JNJ", "UNH", "XOM", "CVX", "PG", "KO", "WMT", "HD", "CAT", "DE",
        "PLD", "AMT", "NEE", "DIS", "INTU", "BKNG", "MU", "TXN", "AVGO", "LLY",
    ),
    min_date: str = "2024-01-01",
    max_date: str = "2026-10-29",
) -> dict[str, Any]:
    """Calibrate SEC EDGAR EVENTS and Option A SF1 against Sharadar across a stratified 30-stock panel."""
    # Look up CIKs from Sharadar tickers.csv
    tickers_zip = raw_sealed_dir / "tickers" / "archive.zip"
    ticker_to_cik: dict[str, int] = {}
    with zipfile.ZipFile(tickers_zip) as zf:
        member = [m for m in zf.infolist() if m.filename.lower().endswith(".csv")][0]
        with zf.open(member) as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                t = row["ticker"].strip().upper()
                if t in sample_tickers and row["table"] == "SF1" and row["isdelisted"] == "N":
                    cik = extract_cik_from_secfilings(row.get("secfilings"))
                    if cik is not None:
                        ticker_to_cik[t] = cik

    t_list_sql = ", ".join(f"'{t}'" for t in sorted(ticker_to_cik))
    sh_events = _load_sharadar_csv_filtered(
        raw_sealed_dir,
        "events",
        f"ticker IN ({t_list_sql}) AND CAST(date AS VARCHAR) >= '{min_date}' AND CAST(date AS VARCHAR) <= '{max_date}'",
    )
    sh_sf1 = _load_sharadar_csv_filtered(
        raw_sealed_dir,
        "fundamentals",
        f"ticker IN ({t_list_sql}) AND CAST(date AS VARCHAR) >= '{min_date}' AND CAST(date AS VARCHAR) <= '{max_date}'",
    )
    sh_stocks = _load_sharadar_csv_filtered(
        raw_sealed_dir,
        "stocks",
        f"ticker IN ({t_list_sql}) AND CAST(date AS VARCHAR) >= '2023-12-01' AND CAST(date AS VARCHAR) <= '{max_date}'",
    )

    sh_splits = _load_sharadar_csv_filtered(
        raw_sealed_dir,
        "actions",
        f"ticker IN ({t_list_sql}) AND action = 'split' AND CAST(date AS VARCHAR) >= '{min_date}' AND CAST(date AS VARCHAR) <= '{max_date}'",
    )

    ev_frames = []
    sf1_frames = []
    for t, cik in sorted(ticker_to_cik.items()):
        sub = sec.fetch_submissions(cik, history_since=min_date)
        if sub:
            ev_frames.append(extract_events_from_submissions(t, sub, start_date=min_date, end_date=max_date))
        cf = sec.fetch_companyfacts(cik)
        if cf:
            px_sub = sh_stocks[sh_stocks["ticker"] == t].copy()
            px_s = None
            if not px_sub.empty:
                px_sub["date"] = pd.to_datetime(px_sub["date"])
                # Use closeunadj so filing-date price matches filing-date unadjusted sharesbas!
                px_s = px_sub.set_index("date")["closeunadj"].astype(float).sort_index()
            parsed = parse_companyfacts_to_sf1(
                t, cf, min_date=min_date, max_date=max_date, price_series=px_s, lastupdated=date.fromisoformat(max_date)
            )
            # Apply post-filing splits within [min_date, max_date] just like Gold does,
            # so historical overlap comparison aligns to Sharadar's split-adjusted basis!
            t_splits = sh_splits[sh_splits["ticker"] == t]
            if not parsed.empty and not t_splits.empty:
                parsed = parsed.copy()
                for sp in t_splits.itertuples(index=False):
                    sp_d = pd.Timestamp(sp.date).date()
                    sp_r = float(sp.value)
                    if sp_r > 0 and abs(sp_r - 1.0) > 1e-6:
                        pre = parsed["date"] < sp_d
                        for c in ("eps", "epsdil", "epsusd", "dps", "bvps", "tbvps", "fcfps", "sps", "price"):
                            parsed.loc[pre, c] = pd.to_numeric(parsed.loc[pre, c], errors="coerce") / sp_r
                        for c in ("sharesbas", "shareswa", "shareswadil"):
                            parsed.loc[pre, c] = pd.to_numeric(parsed.loc[pre, c], errors="coerce") * sp_r
            sf1_frames.append(parsed)

    # 1. EVENTS comparison
    ours_ev = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame(columns=["ticker", "date", "eventcodes"])
    sh_ev = sh_events.copy()
    sh_ev["date_s"] = pd.to_datetime(sh_ev["date"]).dt.strftime("%Y-%m-%d")
    ours_ev["date_s"] = pd.to_datetime(ours_ev["date"]).dt.strftime("%Y-%m-%d")

    sh_pairs = {
        (r.ticker, r.date_s, code)
        for r in sh_ev.itertuples(index=False)
        for code in str(r.eventcodes).split("|")
        if code
    }
    our_pairs = {
        (r.ticker, r.date_s, code)
        for r in ours_ev.itertuples(index=False)
        for code in str(r.eventcodes).split("|")
        if code
    }
    ev_hits = sh_pairs & our_pairs
    events_report = {
        "tickers_tested": len(ticker_to_cik),
        "sharadar_event_pairs": len(sh_pairs),
        "ours_event_pairs": len(our_pairs),
        "matched_pairs": len(ev_hits),
        "recall_pct": round(100.0 * len(ev_hits) / max(1, len(sh_pairs)), 2),
        "precision_pct": round(100.0 * len(ev_hits) / max(1, len(our_pairs)), 2),
    }

    # 2. SF1 column-by-column parity on ARQ and ART
    ours_sf1 = pd.concat(sf1_frames, ignore_index=True) if sf1_frames else pd.DataFrame()
    sh_sf1 = sh_sf1.copy()
    sh_sf1["cal_s"] = pd.to_datetime(sh_sf1["calendardate"]).dt.strftime("%Y-%m-%d")
    ours_sf1["cal_s"] = pd.to_datetime(ours_sf1["calendardate"]).dt.strftime("%Y-%m-%d")

    key_metrics = [
        "revenue", "cor", "gp", "opex", "opinc", "ebit", "ebitda", "intexp", "taxexp",
        "netinc", "netinccmn", "eps", "epsdil", "ncfo", "capex", "fcf", "depamor",
        "assets", "assetsc", "cashneq", "receivables", "inventory", "ppnenet", "intangibles",
        "liabilities", "liabilitiesc", "payables", "debt", "equity", "invcap",
        "sharesbas", "shareswa", "marketcap", "ev", "grossmargin", "netmargin",
        "roic", "roe", "roa", "pe", "pb", "ps", "evebitda",
    ]
    sf1_report: dict[str, Any] = {}
    for dim in ("ARQ", "ART"):
        s_d = sh_sf1[sh_sf1["dimension"] == dim].drop_duplicates(["ticker", "cal_s"])
        o_d = ours_sf1[ours_sf1["dimension"] == dim].drop_duplicates(["ticker", "cal_s"])
        m = s_d.merge(o_d, on=["ticker", "cal_s"], suffixes=("_sh", "_our"))
        col_stats: dict[str, Any] = {}
        for col in key_metrics:
            c_sh = pd.to_numeric(m[f"{col}_sh"], errors="coerce")
            c_our = pd.to_numeric(m[f"{col}_our"], errors="coerce")
            both = pd.DataFrame({"sh": c_sh, "our": c_our}).dropna()
            sh_nonnull = int(c_sh.notna().sum())
            if len(both) < 5:
                col_stats[col] = {"n_both": len(both), "n_sh": sh_nonnull, "spearman": None, "med_rel_err_pct": None}
                continue
            sp = float(both["sh"].rank().corr(both["our"].rank()))
            nz = both[both["sh"].abs() > 1e-6]
            med_err = float(((nz["our"] - nz["sh"]).abs() / nz["sh"].abs()).median() * 100.0) if len(nz) else 0.0
            col_stats[col] = {
                "n_both": len(both),
                "n_sh": sh_nonnull,
                "coverage_pct": round(100.0 * len(both) / max(1, sh_nonnull), 1),
                "spearman": round(sp, 4) if np.isfinite(sp) else None,
                "med_rel_err_pct": round(med_err, 3),
            }
        sf1_report[dim] = {
            "sharadar_rows": len(s_d),
            "ours_rows": len(o_d),
            "matched_rows": len(m),
            "columns": col_stats,
        }

    return {
        "window": [min_date, max_date],
        "events": events_report,
        "sf1": sf1_report,
    }


def save_calibration_report(report: dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return dest
