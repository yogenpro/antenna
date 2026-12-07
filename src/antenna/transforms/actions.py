"""Reconcile Massive + Alpaca + Nasdaq + symdir corporate actions into Sharadar ACTIONS format.

Also detects daily price/listing anomalies (e.g. missed reverse splits, large ETF special
dividends, or sudden delistings) for the audit review queue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from antenna.collectors.massive import normalize_sharadar_ticker

ACTION_SILVER_COLUMNS = [
    "date",
    "action",
    "ticker",
    "name",
    "value_unadj",
    "contraticker",
    "contraname",
    "source",
]


def _norm_ticker(t: str | None) -> str:
    return normalize_sharadar_ticker(t or "")


def normalize_massive_splits(raw_splits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in raw_splits or []:
        t = _norm_ticker(r.get("ticker"))
        d = str(r.get("execution_date") or "")[:10]
        sf = r.get("split_from")
        st = r.get("split_to")
        if not t or not d or not sf or not st:
            continue
        try:
            ratio = float(st) / float(sf)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if not np.isfinite(ratio) or ratio <= 0 or abs(ratio - 1.0) < 1e-6:
            continue
        rows.append(
            {
                "date": d,
                "action": "split",
                "ticker": t,
                "name": "",
                "value_unadj": ratio,
                "contraticker": "N/A",
                "contraname": "N/A",
                "source": "massive",
            }
        )
    return rows


def normalize_massive_dividends(raw_divs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in raw_divs or []:
        t = _norm_ticker(r.get("ticker"))
        d = str(r.get("ex_dividend_date") or "")[:10]
        amt = r.get("cash_amount")
        curr = str(r.get("currency") or "USD").upper()
        if not t or not d or amt is None or curr != "USD":
            continue
        try:
            val = float(amt)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val <= 0:
            continue
        rows.append(
            {
                "date": d,
                "action": "dividend",
                "ticker": t,
                "name": "",
                "value_unadj": val,
                "contraticker": "N/A",
                "contraname": "N/A",
                "source": "massive",
            }
        )
    return rows


def normalize_alpaca_actions(raw_ca: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Map Alpaca's 16 corporate-action categories into Sharadar action types."""
    rows: list[dict[str, Any]] = []
    if not raw_ca:
        return rows

    # 1. Splits (forward_splits, reverse_splits, unit_splits)
    for cat in ("forward_splits", "reverse_splits", "unit_splits"):
        for r in raw_ca.get(cat) or []:
            t = _norm_ticker(r.get("symbol"))
            d = str(r.get("ex_date") or r.get("process_date") or "")[:10]
            old_r = r.get("old_rate")
            new_r = r.get("new_rate")
            if not t or not d or not old_r or not new_r:
                continue
            try:
                ratio = float(new_r) / float(old_r)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if not np.isfinite(ratio) or ratio <= 0 or abs(ratio - 1.0) < 1e-6:
                continue
            rows.append(
                {
                    "date": d,
                    "action": "split",
                    "ticker": t,
                    "name": "",
                    "value_unadj": ratio,
                    "contraticker": "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    # 2. Cash dividends + capital gains distributions
    for cat in ("cash_dividends", "capital_gains_distributions"):
        for r in raw_ca.get(cat) or []:
            t = _norm_ticker(r.get("symbol"))
            d = str(r.get("ex_date") or r.get("process_date") or "")[:10]
            rate = r.get("rate")
            if not t or not d or rate is None:
                continue
            try:
                val = float(rate)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(val) or val <= 0:
                continue
            rows.append(
                {
                    "date": d,
                    "action": "dividend",
                    "ticker": t,
                    "name": "",
                    "value_unadj": val,
                    "contraticker": "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    # 3. Stock dividends -> split ratio (Alpaca `rate` is already total multiplier e.g. 1.05;
    #    handle fractional <= 1.0 rates defensively as 1 + rate)
    for r in raw_ca.get("stock_dividends") or []:
        t = _norm_ticker(r.get("symbol"))
        d = str(r.get("ex_date") or r.get("process_date") or "")[:10]
        rate = r.get("rate")
        if not t or not d or rate is None:
            continue
        try:
            rv = float(rate)
            ratio = rv if rv > 1.0 else (1.0 + rv)
        except (TypeError, ValueError):
            continue
        if np.isfinite(ratio) and ratio > 1.0 + 1e-6:
            rows.append(
                {
                    "date": d,
                    "action": "split",
                    "ticker": t,
                    "name": "",
                    "value_unadj": ratio,
                    "contraticker": "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    # 4. Spin-offs
    for r in raw_ca.get("spin_offs") or []:
        src = _norm_ticker(r.get("source_symbol"))
        new = _norm_ticker(r.get("new_symbol"))
        d = str(r.get("ex_date") or r.get("process_date") or "")[:10]
        ratio = None
        try:
            if r.get("source_rate") and r.get("new_rate"):
                ratio = float(r["new_rate"]) / float(r["source_rate"])
        except (TypeError, ValueError, ZeroDivisionError):
            ratio = None
        if src and d:
            rows.append(
                {
                    "date": d,
                    "action": "spinoff",
                    "ticker": src,
                    "name": "",
                    "value_unadj": ratio,
                    "contraticker": new or "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )
        if new and d:
            rows.append(
                {
                    "date": d,
                    "action": "spunofffrom",
                    "ticker": new,
                    "name": "",
                    "value_unadj": ratio,
                    "contraticker": src or "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    # 5. Cash / stock / mixed mergers
    for r in raw_ca.get("cash_mergers") or []:
        acqee = _norm_ticker(r.get("acquiree_symbol"))
        acqr = _norm_ticker(r.get("acquirer_symbol")) or "N/A"
        d = str(r.get("effective_date") or r.get("process_date") or "")[:10]
        rate = float(r["rate"]) if r.get("rate") is not None else None
        if acqee and d:
            rows.append(
                {
                    "date": d,
                    "action": "acquisitioncash",
                    "ticker": acqee,
                    "name": "",
                    "value_unadj": rate,
                    "contraticker": acqr,
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )
            rows.append(
                {
                    "date": d,
                    "action": "acquisitionby",
                    "ticker": acqee,
                    "name": "",
                    "value_unadj": None,
                    "contraticker": acqr,
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    for cat in ("stock_mergers", "stock_and_cash_mergers"):
        for r in raw_ca.get(cat) or []:
            acqee = _norm_ticker(r.get("acquiree_symbol"))
            acqr = _norm_ticker(r.get("acquirer_symbol")) or "N/A"
            d = str(r.get("effective_date") or r.get("process_date") or "")[:10]
            ratio = None
            try:
                if r.get("acquiree_rate") and r.get("acquirer_rate"):
                    ratio = float(r["acquirer_rate"]) / float(r["acquiree_rate"])
            except (TypeError, ValueError, ZeroDivisionError):
                ratio = None
            if acqee and d:
                rows.append(
                    {
                        "date": d,
                        "action": "acquisitionstock",
                        "ticker": acqee,
                        "name": "",
                        "value_unadj": ratio,
                        "contraticker": acqr,
                        "contraname": "N/A",
                        "source": "alpaca",
                    }
                )
                if cat == "stock_and_cash_mergers" and r.get("cash_rate") is not None:
                    rows.append(
                        {
                            "date": d,
                            "action": "acquisitioncash",
                            "ticker": acqee,
                            "name": "",
                            "value_unadj": float(r["cash_rate"]),
                            "contraticker": acqr,
                            "contraname": "N/A",
                            "source": "alpaca",
                        }
                    )
                rows.append(
                    {
                        "date": d,
                        "action": "acquisitionby",
                        "ticker": acqee,
                        "name": "",
                        "value_unadj": None,
                        "contraticker": acqr,
                        "contraname": "N/A",
                        "source": "alpaca",
                    }
                )

    # 6. Name / ticker changes
    for r in raw_ca.get("name_changes") or []:
        old_s = _norm_ticker(r.get("old_symbol"))
        new_s = _norm_ticker(r.get("new_symbol"))
        d = str(r.get("process_date") or "")[:10]
        if old_s and new_s and old_s != new_s and d:
            rows.append(
                {
                    "date": d,
                    "action": "tickerchangefrom",
                    "ticker": old_s,
                    "name": "",
                    "value_unadj": None,
                    "contraticker": new_s,
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )
            rows.append(
                {
                    "date": d,
                    "action": "tickerchangeto",
                    "ticker": new_s,
                    "name": "",
                    "value_unadj": None,
                    "contraticker": old_s,
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    # 7. Worthless removals / bankruptcies
    for r in raw_ca.get("worthless_removals") or []:
        t = _norm_ticker(r.get("symbol"))
        d = str(r.get("process_date") or "")[:10]
        if t and d:
            rows.append(
                {
                    "date": d,
                    "action": "bankruptcyliquidation",
                    "ticker": t,
                    "name": "",
                    "value_unadj": 0.0,
                    "contraticker": "N/A",
                    "contraname": "N/A",
                    "source": "alpaca",
                }
            )

    return rows


@dataclass
class ReconciledActions:
    actions_df: pd.DataFrame
    discrepancies: list[dict[str, Any]]


def reconcile_actions(
    existing_ext: pd.DataFrame | None,
    *,
    massive_splits: list[dict[str, Any]] | None = None,
    massive_divs: list[dict[str, Any]] | None = None,
    alpaca_ca: dict[str, list[dict[str, Any]]] | None = None,
    nasdaq_divs: dict[str, dict[str, float]] | None = None,
    symdir_actions: list[dict[str, Any]] | None = None,
    manual_overrides: pd.DataFrame | None = None,
    name_lookup: dict[str, str] | None = None,
) -> ReconciledActions:
    """Merge, deduplicate, and cross-check corporate actions across all sources.

    Precedence for identical (ticker, date, action):
      manual_override > massive > alpaca > nasdaq > symdir
    Same-day multiple cash dividends on one ticker from the same source are summed
    (e.g. regular + special distribution on the same ex-date).
    """
    candidates: list[dict[str, Any]] = []
    if existing_ext is not None and not existing_ext.empty:
        for row in existing_ext.to_dict(orient="records"):
            row["date"] = str(row["date"])[:10]
            candidates.append(row)

    candidates.extend(normalize_massive_splits(massive_splits or []))
    candidates.extend(normalize_massive_dividends(massive_divs or []))
    candidates.extend(normalize_alpaca_actions(alpaca_ca or {}))

    for ticker, div_map in (nasdaq_divs or {}).items():
        for d_s, amt in div_map.items():
            if amt > 0:
                candidates.append(
                    {
                        "date": str(d_s)[:10],
                        "action": "dividend",
                        "ticker": _norm_ticker(ticker),
                        "name": "",
                        "value_unadj": float(amt),
                        "contraticker": "N/A",
                        "contraname": "N/A",
                        "source": "nasdaq",
                    }
                )

    for sa in symdir_actions or []:
        rec = dict(sa)
        rec["date"] = str(rec["date"])[:10]
        rec.setdefault("value_unadj", rec.pop("value", None))
        rec.setdefault("source", "symdir")
        candidates.append(rec)

    if manual_overrides is not None and not manual_overrides.empty:
        for row in manual_overrides.to_dict(orient="records"):
            rec = dict(row)
            rec["date"] = str(rec["date"])[:10]
            rec["ticker"] = _norm_ticker(rec["ticker"])
            rec["value_unadj"] = float(rec["value_unadj"]) if pd.notna(rec.get("value_unadj")) else None
            rec["source"] = "manual"
            candidates.append(rec)

    if not candidates:
        return ReconciledActions(pd.DataFrame(columns=ACTION_SILVER_COLUMNS), [])

    df = pd.DataFrame(candidates)
    for col in ACTION_SILVER_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[ACTION_SILVER_COLUMNS].copy()
    df["ticker"] = df["ticker"].astype(str).map(_norm_ticker)
    df["action"] = df["action"].astype(str).str.strip().str.lower()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["contraticker"] = df["contraticker"].fillna("N/A").astype(str)
    df["contraname"] = df["contraname"].fillna("N/A").astype(str)
    df["name"] = df["name"].fillna("").astype(str)

    if name_lookup:
        empty_name = df["name"] == ""
        df.loc[empty_name, "name"] = df.loc[empty_name, "ticker"].map(name_lookup).fillna("")

    # Sum same-day dividends WITHIN each (ticker, date, source) before cross-source dedup
    is_div = df["action"] == "dividend"
    div_df = df[is_div].copy()
    other_df = df[~is_div].copy()

    discrepancies: list[dict[str, Any]] = []
    source_rank = {"manual": 0, "massive": 1, "alpaca": 2, "nasdaq": 3, "symdir": 4}

    if not div_df.empty:
        div_df["value_unadj"] = pd.to_numeric(div_df["value_unadj"], errors="coerce")
        div_df = div_df.dropna(subset=["value_unadj"])
        # Deduplicate exact duplicate rows per source before summing distinct distributions
        div_df = div_df.drop_duplicates(subset=["date", "ticker", "source", "value_unadj"])
        by_src = (
            div_df.groupby(["date", "ticker", "source"], as_index=False)
            .agg({"value_unadj": "sum", "name": "first"})
        )
        by_src["_rank"] = by_src["source"].map(source_rank).fillna(9)
        by_src = by_src.sort_values(["date", "ticker", "_rank"])

        kept_divs = []
        for (d, t), grp in by_src.groupby(["date", "ticker"], sort=False):
            vals = grp["value_unadj"].to_numpy(dtype=float)
            if len(vals) >= 2 and vals.min() > 0 and (vals.max() / vals.min() - 1.0) > 0.03:
                discrepancies.append(
                    {
                        "kind": "dividend_mismatch",
                        "date": d,
                        "ticker": t,
                        "sources": dict(zip(grp["source"], vals.round(6), strict=True)),
                    }
                )
            top = grp.iloc[0]
            kept_divs.append(
                {
                    "date": d,
                    "action": "dividend",
                    "ticker": t,
                    "name": top["name"],
                    "value_unadj": float(top["value_unadj"]),
                    "contraticker": "N/A",
                    "contraname": "N/A",
                    "source": top["source"],
                }
            )
        div_clean = pd.DataFrame(kept_divs, columns=ACTION_SILVER_COLUMNS)
    else:
        div_clean = pd.DataFrame(columns=ACTION_SILVER_COLUMNS)

    # Deduplicate splits and cross-check ratios
    if not other_df.empty:
        other_df["_rank"] = other_df["source"].map(source_rank).fillna(9)
        other_df = other_df.sort_values(["date", "ticker", "action", "_rank"])

        splits_only = other_df[other_df["action"] == "split"]
        for (d, t), grp in splits_only.groupby(["date", "ticker"], sort=False):
            vals = pd.to_numeric(grp["value_unadj"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) >= 2 and vals.min() > 0 and (vals.max() / vals.min() - 1.0) > 0.01:
                discrepancies.append(
                    {
                        "kind": "split_mismatch",
                        "date": d,
                        "ticker": t,
                        "sources": dict(zip(grp["source"], vals.round(6), strict=True)),
                    }
                )

        other_clean = other_df.drop_duplicates(
            subset=["date", "ticker", "action", "contraticker"], keep="first"
        ).drop(columns=["_rank"])
    else:
        other_clean = pd.DataFrame(columns=ACTION_SILVER_COLUMNS)

    non_empty = [x for x in (div_clean, other_clean) if not x.empty]
    merged = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(columns=ACTION_SILVER_COLUMNS)
    merged["date"] = pd.to_datetime(merged["date"]).dt.date
    merged = merged.sort_values(["date", "ticker", "action"]).reset_index(drop=True)
    return ReconciledActions(merged, discrepancies)


def detect_price_anomalies(
    prev_bars: pd.DataFrame,
    curr_bars: pd.DataFrame,
    actions_on_date: pd.DataFrame,
    *,
    drop_threshold: float = -0.35,
    jump_threshold: float = 0.80,
    etf_tickers: set[str] | None = None,
    etf_drop_threshold: float = -0.22,
    min_price: float = 2.0,
) -> list[dict[str, Any]]:
    """Flag unexplained overnight unadjusted jumps/drops (missed splits or special dividends)."""
    if prev_bars.empty or curr_bars.empty:
        return []
    explained: set[str] = set()
    if not actions_on_date.empty:
        explained = set(
            actions_on_date.loc[
                actions_on_date["action"].isin(["split", "dividend", "spinoff", "spinoffdividend"]),
                "ticker",
            ].astype(str)
        )
    p0 = prev_bars[["ticker", "close_unadj"]].rename(columns={"close_unadj": "prev_close"})
    p1 = curr_bars[["ticker", "date", "close_unadj"]]
    joined = p1.merge(p0, on="ticker", how="inner")
    joined = joined[(joined["prev_close"] >= min_price) & (joined["close_unadj"] > 0)]
    if joined.empty:
        return []
    joined["ret"] = joined["close_unadj"] / joined["prev_close"] - 1.0
    is_etf = joined["ticker"].isin(etf_tickers) if etf_tickers else pd.Series(False, index=joined.index)
    move_flag = (
        (joined["ret"] <= drop_threshold)
        | (joined["ret"] >= jump_threshold)
        | (is_etf & (joined["ret"] <= etf_drop_threshold))
    )
    flagged = joined[move_flag & (~joined["ticker"].isin(explained))]
    out: list[dict[str, Any]] = []
    for row in flagged.itertuples(index=False):
        out.append(
            {
                "kind": "unexplained_overnight_move",
                "date": str(row.date)[:10],
                "ticker": str(row.ticker),
                "prev_close_unadj": round(float(row.prev_close), 4),
                "close_unadj": round(float(row.close_unadj), 4),
                "pct_move": round(float(row.ret) * 100.0, 2),
            }
        )
    return out
