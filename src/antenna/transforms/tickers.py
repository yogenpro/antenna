"""Canonical entity master (Sharadar TICKERS schema + permaticker/CIK/FIGI resolution).

Preserves every historical Sharadar permaticker, sector, industry, and metadata field from
base/tickers.parquet, mints deterministic synthetic permatickers (>= 900_000_000) for new
post-cutoff IPOs/ETFs, handles ticker recycling (renaming old delisted tickers with numeric
suffixes like XYZ1), and classifies symbols cleanly into SEP (equities) vs SFP (funds/ETFs).
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, timedelta
from typing import Any

import pandas as pd

TICKER_COLUMNS = [
    "table",
    "permaticker",
    "ticker",
    "name",
    "exchange",
    "isdelisted",
    "category",
    "cusips",
    "siccode",
    "sicsector",
    "sicindustry",
    "figi",
    "famaindustry",
    "sector",
    "industry",
    "scalemarketcap",
    "scalerevenue",
    "relatedtickers",
    "currency",
    "location",
    "lastupdated",
    "firstadded",
    "firstpricedate",
    "lastpricedate",
    "firstquarter",
    "lastquarter",
    "secfilings",
    "companysite",
]

_CIK_RE = re.compile(r"CIK=(\d+)", re.IGNORECASE)


def extract_cik_from_secfilings(url: str | None) -> int | None:
    if not url or not isinstance(url, str):
        return None
    m = _CIK_RE.search(url)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def synthetic_permaticker(identity_key: str) -> str:
    """Deterministic synthetic permaticker in [900000000, 999999999] for new entities."""
    h = int(hashlib.sha256(identity_key.encode("utf-8")).hexdigest()[:12], 16)
    return str(900_000_000 + (h % 99_999_999))


def sic_to_sector(sic: int | str | None) -> str:
    """Deterministic 4-digit SEC SIC -> Sharadar 11-sector map (used for brand-new IPOs)."""
    if sic is None or str(sic).strip() == "":
        return ""
    try:
        code = int(str(sic).strip())
    except ValueError:
        return ""
    if code == 6798 or (6500 <= code <= 6599):
        return "Real Estate"
    if 6000 <= code <= 6799:
        return "Financial Services"
    if (1300 <= code <= 1399) or (2900 <= code <= 2999) or (4610 <= code <= 4619) or code == 5172:
        return "Energy"
    if 4900 <= code <= 4999:
        return "Utilities"
    if (2830 <= code <= 2836) or (3840 <= code <= 3851) or (8000 <= code <= 8099) or code in (5122, 5912):
        return "Healthcare"
    if (
        (3570 <= code <= 3579)
        or (3660 <= code <= 3679)
        or (3812 <= code <= 3829)
        or (7370 <= code <= 7379)
        or code in (3695, 5045, 7389)
    ):
        return "Technology"
    if (4800 <= code <= 4899) or (7800 <= code <= 7849) or (2710 <= code <= 2749) or code in (7310, 7311):
        return "Communication Services"
    if (1000 <= code <= 1499) or (2600 <= code <= 2699) or (2800 <= code <= 2899) or (3200 <= code <= 3399):
        return "Basic Materials"
    if (2000 <= code <= 2199) or (5140 <= code <= 5159) or (5400 <= code <= 5499) or code in (2840, 2844, 5331, 5180, 5190):
        return "Consumer Defensive"
    if (
        (2200 <= code <= 2599)
        or (3000 <= code <= 3199)
        or (3710 <= code <= 3716)
        or (5200 <= code <= 5999)
        or (7000 <= code <= 7299)
        or (7500 <= code <= 7999)
    ):
        return "Consumer Cyclical"
    return "Industrials"


def build_cik_to_ticker_map(
    tickers_df: pd.DataFrame,
    sec_exchange_df: pd.DataFrame | None = None,
) -> dict[int, str]:
    """Build active primary ticker lookup keyed by SEC CIK."""
    out: dict[int, str] = {}
    if not tickers_df.empty and "secfilings" in tickers_df.columns:
        # Prefer SF1 active primary domestic rows first
        df = tickers_df.copy()
        df["_rank"] = 2
        df.loc[(df["table"] == "SF1") & (df["isdelisted"] == "N"), "_rank"] = 0
        df.loc[(df["table"] == "SEP") & (df["isdelisted"] == "N"), "_rank"] = 1
        df = df.sort_values(["_rank", "ticker"])
        for row in df.itertuples(index=False):
            cik = extract_cik_from_secfilings(getattr(row, "secfilings", None))
            if cik is not None and cik not in out:
                out[cik] = str(row.ticker)
    if sec_exchange_df is not None and not sec_exchange_df.empty:
        for row in sec_exchange_df.itertuples(index=False):
            cik = int(row.cik)
            if cik not in out and getattr(row, "ticker", ""):
                out[cik] = str(row.ticker)
    return out


def classify_symbol_tables(
    tickers_df: pd.DataFrame,
    symdir_df: pd.DataFrame | None = None,
) -> tuple[set[str], set[str]]:
    """Return (sep_tickers, sfp_tickers) sets for splitting grouped bars into stocks vs funds."""
    sfp: set[str] = set()
    sep: set[str] = set()
    if not tickers_df.empty:
        active = tickers_df[tickers_df["isdelisted"] != "Y"]
        sfp |= set(active.loc[active["table"] == "SFP", "ticker"].astype(str))
        sep |= set(active.loc[active["table"] == "SEP", "ticker"].astype(str))
    if symdir_df is not None and not symdir_df.empty:
        etfs = set(symdir_df.loc[symdir_df["is_etf"].astype(bool), "ticker"].astype(str))
        non_etfs = set(symdir_df.loc[~symdir_df["is_etf"].astype(bool), "ticker"].astype(str))
        sfp |= etfs
        sep |= non_etfs - sfp
    # Any symbol flagged as fund in SFP stays out of SEP
    sep -= sfp
    return sep, sfp


def _next_recycled_name(existing_tickers: set[str], base_ticker: str) -> str:
    idx = 1
    while f"{base_ticker}{idx}" in existing_tickers:
        idx += 1
    return f"{base_ticker}{idx}"


def update_tickers_master(
    existing_df: pd.DataFrame,
    *,
    observed_date: date,
    symdir_df: pd.DataFrame | None = None,
    massive_tickers: list[dict[str, Any]] | None = None,
    sec_exchange_df: pd.DataFrame | None = None,
    traded_tickers: set[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Update the canonical Sharadar TICKERS master and emit listing/delisting/exchange diffs.

    Returns (updated_tickers_df, discovered_actions) where discovered_actions are candidate
    `listed`, `delisted`, `exchangeto`/`exchangefrom` records for actions reconciliation.
    """
    obs_s = observed_date.isoformat()
    df = existing_df.copy()
    for col in TICKER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[TICKER_COLUMNS].fillna("").astype(str)

    # Index Massive reference metadata by ticker
    massive_by_t: dict[str, dict[str, Any]] = {}
    for item in massive_tickers or []:
        t = str(item.get("ticker", "")).strip().upper()
        if t:
            massive_by_t[t] = item

    sec_by_t: dict[str, int] = {}
    if sec_exchange_df is not None and not sec_exchange_df.empty:
        for row in sec_exchange_df.itertuples(index=False):
            t = str(row.ticker).strip().upper()
            if t and t not in sec_by_t:
                sec_by_t[t] = int(row.cik)

    discovered_actions: list[dict[str, Any]] = []
    if symdir_df is None or symdir_df.empty:
        # Still update lastpricedate for traded tickers
        if traded_tickers:
            mask = (df["isdelisted"] == "N") & (df["ticker"].isin(traded_tickers)) & (df["table"].isin(["SEP", "SFP"]))
            df.loc[mask, "lastpricedate"] = obs_s
            df.loc[mask, "lastupdated"] = obs_s
        return df, discovered_actions

    symdir = symdir_df.copy()
    symdir["ticker"] = symdir["ticker"].astype(str).str.strip().str.upper()
    sym_map = {row.ticker: row for row in symdir.itertuples(index=False)}
    sym_set = set(sym_map.keys())

    # Update lastpricedate for active rows that traded today
    if traded_tickers:
        traded_mask = (df["isdelisted"] == "N") & (df["ticker"].isin(traded_tickers)) & (df["table"].isin(["SEP", "SFP"]))
        df.loc[traded_mask, "lastpricedate"] = obs_s
        df.loc[traded_mask, "lastupdated"] = obs_s

    # Check active SEP/SFP symbols for exchange changes
    active_price_mask = (df["isdelisted"] == "N") & (df["table"].isin(["SEP", "SFP"]))
    existing_active_by_table: dict[str, set[str]] = {
        "SEP": set(df.loc[active_price_mask & (df["table"] == "SEP"), "ticker"]),
        "SFP": set(df.loc[active_price_mask & (df["table"] == "SFP"), "ticker"]),
    }
    all_known_tickers = set(df["ticker"])

    # Detect new listings appearing in symdir
    new_rows: list[dict[str, str]] = []
    for t, srow in sym_map.items():
        target_table = "SFP" if bool(srow.is_etf) else "SEP"
        if t in existing_active_by_table["SEP"] or t in existing_active_by_table["SFP"]:
            # Check exchange migration on existing active symbol
            idx_rows = df.index[active_price_mask & (df["ticker"] == t)]
            for idx in idx_rows:
                old_ex = df.at[idx, "exchange"]
                new_ex = str(srow.exchange)
                if old_ex and new_ex and old_ex != new_ex:
                    df.at[idx, "exchange"] = new_ex
                    df.at[idx, "lastupdated"] = obs_s
                    if df.at[idx, "table"] == target_table:
                        discovered_actions.append(
                            {
                                "date": obs_s,
                                "action": "exchangefrom",
                                "ticker": t,
                                "name": df.at[idx, "name"] or str(srow.name),
                                "value": None,
                                "contraticker": old_ex,
                                "contraname": old_ex,
                            }
                        )
                        discovered_actions.append(
                            {
                                "date": obs_s,
                                "action": "exchangeto",
                                "ticker": t,
                                "name": df.at[idx, "name"] or str(srow.name),
                                "value": None,
                                "contraticker": new_ex,
                                "contraname": new_ex,
                            }
                        )
            continue

        # Handle ticker recycling: if an old DELISTED row holds this ticker with a different CIK/FIGI, rename old row -> T1
        m_meta = massive_by_t.get(t, {})
        new_cik = int(m_meta["cik"]) if m_meta.get("cik") and str(m_meta["cik"]).isdigit() else sec_by_t.get(t)
        new_figi = str(m_meta.get("composite_figi") or "")
        delisted_same = df.index[(df["isdelisted"] == "Y") & (df["ticker"] == t)]
        if len(delisted_same) > 0:
            old_cik = extract_cik_from_secfilings(df.at[delisted_same[0], "secfilings"])
            old_figi = df.at[delisted_same[0], "figi"]
            is_different_entity = (
                (new_cik is not None and old_cik is not None and new_cik != old_cik)
                or (new_figi and old_figi and new_figi != old_figi)
            )
            if is_different_entity:
                recycled = _next_recycled_name(all_known_tickers, t)
                all_known_tickers.add(recycled)
                df.loc[delisted_same, "ticker"] = recycled
                df.loc[delisted_same, "lastupdated"] = obs_s

        # Create new entry for SEP/SFP (and SF1 if US domestic SEC filer)
        m_type = str(m_meta.get("type") or "").upper()
        if target_table == "SFP":
            category = "ETF"
        elif m_type == "ADRC":
            category = "ADR Common Stock"
        else:
            category = "Domestic Common Stock"

        id_seed = f"{target_table}:{new_cik or ''}:{new_figi or ''}:{t}:{obs_s}"
        perma = synthetic_permaticker(id_seed)
        sec_url = (
            f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={new_cik:010d}"
            if new_cik is not None
            else ""
        )
        name_clean = str(m_meta.get("name") or srow.name or t).strip().upper()
        base_rec = {col: "" for col in TICKER_COLUMNS}
        base_rec.update(
            {
                "table": target_table,
                "permaticker": perma,
                "ticker": t,
                "name": name_clean,
                "exchange": str(srow.exchange),
                "isdelisted": "N",
                "category": category,
                "figi": new_figi,
                "currency": str(m_meta.get("currency_name") or "usd").upper(),
                "lastupdated": obs_s,
                "firstadded": obs_s,
                "firstpricedate": obs_s if (traded_tickers and t in traded_tickers) else "",
                "lastpricedate": obs_s if (traded_tickers and t in traded_tickers) else "",
                "secfilings": sec_url,
            }
        )
        new_rows.append(base_rec)
        all_known_tickers.add(t)

        # Also register in SF1 if non-ETF with an SEC CIK
        if target_table == "SEP" and new_cik is not None:
            sf1_rec = dict(base_rec)
            sf1_rec["table"] = "SF1"
            new_rows.append(sf1_rec)

        discovered_actions.append(
            {
                "date": obs_s,
                "action": "listed",
                "ticker": t,
                "name": name_clean,
                "value": None,
                "contraticker": "N/A",
                "contraname": "N/A",
            }
        )

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows, columns=TICKER_COLUMNS)], ignore_index=True)

    # Mark previously active exchange-listed tickers missing from today's symdir AND not trading
    # (only if confirmed absent from symdir; keep conservative so single-day glitches don't delist!)
    if sym_set:
        major_ex = {"NYSE", "NASDAQ", "NYSEMKT", "NYSEARCA", "BATS"}
        # Only flag delisted if lastpricedate is > 5 calendar days stale and absent from symdir
        stale_cutoff = (observed_date - timedelta(days=7)).isoformat()
        gone_mask = (
            (df["isdelisted"] == "N")
            & (df["table"].isin(["SEP", "SFP"]))
            & (df["exchange"].isin(major_ex))
            & (~df["ticker"].isin(sym_set))
            & (df["lastpricedate"] != "")
            & (df["lastpricedate"] <= stale_cutoff)
        )
        gone_tickers = sorted(set(df.loc[gone_mask, "ticker"]))
        if gone_tickers:
            df.loc[df["ticker"].isin(gone_tickers) & (df["isdelisted"] == "N"), "isdelisted"] = "Y"
            df.loc[df["ticker"].isin(gone_tickers), "lastupdated"] = obs_s
            for gt in gone_tickers:
                gname = df.loc[df["ticker"] == gt, "name"].iloc[0]
                discovered_actions.append(
                    {
                        "date": obs_s,
                        "action": "delisted",
                        "ticker": gt,
                        "name": gname,
                        "value": None,
                        "contraticker": "N/A",
                        "contraname": "N/A",
                    }
                )

    return df.reset_index(drop=True), discovered_actions
