"""Sharadar DAILY table builder (derived strictly from SEP prices + SF1 ART filings).

Sharadar DAILY exact conventions (verified against descriptions.csv & daily.csv):
- `marketcap` and `ev` are in **USD MILLIONS** (not dollars!).
- Derived using latest point-in-time `ART` row with `sf1.date <= price.date`.
- `marketcap = (sharesbas * close_aligned * sharefactor) / 1e6`
- `ev = marketcap + (debtusd - cashnequsd) / 1e6`
- `pe = marketcap / (netinccmnusd / 1e6)`, `pb = marketcap / (equityusd / 1e6)`,
  `ps = marketcap / (revenueusd / 1e6)`, `evebit = ev / (ebitusd / 1e6)`,
  `evebitda = ev / (ebitdausd / 1e6)`.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

DAILY_COLUMNS = [
    "ticker",
    "date",
    "lastupdated",
    "ev",
    "evebit",
    "evebitda",
    "marketcap",
    "pb",
    "pe",
    "ps",
]


def build_daily_metrics(
    sep_prices: pd.DataFrame,
    sf1_art: pd.DataFrame,
    *,
    lastupdated: date | None = None,
) -> pd.DataFrame:
    """Compute Sharadar DAILY rows via point-in-time ASOF join of SEP prices to SF1 ART."""
    if sep_prices is None or sep_prices.empty or sf1_art is None or sf1_art.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    upd = (lastupdated or date.today()).isoformat()
    con = duckdb.connect(":memory:")
    con.register("sep_in", sep_prices)
    con.register("sf1_in", sf1_art)

    # Note: sep_in should have split-aligned `close` matching sf1_in `sharesbas` split basis!
    sql = f"""
        WITH sep_clean AS (
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS date,
                CAST(close AS DOUBLE) AS close
            FROM sep_in
            WHERE close IS NOT NULL AND close > 0
        ),
        art_clean AS (
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS sf1_date,
                CAST(sharesbas AS DOUBLE) AS sharesbas,
                COALESCE(CAST(sharefactor AS DOUBLE), 1.0) AS sharefactor,
                COALESCE(CAST(debtusd AS DOUBLE), 0.0) AS debtusd,
                COALESCE(CAST(cashnequsd AS DOUBLE), 0.0) AS cashnequsd,
                CAST(ebitusd AS DOUBLE) AS ebitusd,
                CAST(ebitdausd AS DOUBLE) AS ebitdausd,
                CAST(equityusd AS DOUBLE) AS equityusd,
                CAST(netinccmnusd AS DOUBLE) AS netinccmnusd,
                CAST(revenueusd AS DOUBLE) AS revenueusd
            FROM sf1_in
            WHERE dimension = 'ART' AND sharesbas IS NOT NULL AND sharesbas > 0
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, CAST(date AS DATE) ORDER BY reportperiod DESC) = 1
        ),
        joined AS (
            SELECT
                p.ticker,
                p.date,
                (p.close * f.sharesbas * f.sharefactor) / 1e6 AS mcap_m,
                f.debtusd / 1e6 AS debt_m,
                f.cashnequsd / 1e6 AS cash_m,
                f.ebitusd / 1e6 AS ebit_m,
                f.ebitdausd / 1e6 AS ebitda_m,
                f.equityusd / 1e6 AS equity_m,
                f.netinccmnusd / 1e6 AS ni_m,
                f.revenueusd / 1e6 AS rev_m
            FROM sep_clean p
            ASOF JOIN art_clean f
                ON p.ticker = f.ticker AND p.date >= f.sf1_date
            WHERE f.sf1_date IS NOT NULL
              AND DATE_DIFF('day', f.sf1_date, p.date) <= 500
        )
        SELECT
            ticker,
            date,
            DATE '{upd}' AS lastupdated,
            ROUND(mcap_m + debt_m - cash_m, 1) AS ev,
            CASE WHEN ebit_m IS NOT NULL AND ebit_m != 0 THEN ROUND((mcap_m + debt_m - cash_m) / ebit_m, 1) ELSE NULL END AS evebit,
            CASE WHEN ebitda_m IS NOT NULL AND ebitda_m != 0 THEN ROUND((mcap_m + debt_m - cash_m) / ebitda_m, 1) ELSE NULL END AS evebitda,
            ROUND(mcap_m, 1) AS marketcap,
            CASE WHEN equity_m IS NOT NULL AND equity_m != 0 THEN ROUND(mcap_m / equity_m, 1) ELSE NULL END AS pb,
            CASE WHEN ni_m IS NOT NULL AND ni_m != 0 THEN ROUND(mcap_m / ni_m, 1) ELSE NULL END AS pe,
            CASE WHEN rev_m IS NOT NULL AND rev_m != 0 THEN ROUND(mcap_m / rev_m, 1) ELSE NULL END AS ps
        FROM joined
        ORDER BY ticker, date
    """
    out = con.execute(sql).df()
    con.close()
    if not out.empty:
        out["date"] = pd.to_datetime(out["date"]).dt.date
        out["lastupdated"] = pd.to_datetime(out["lastupdated"]).dt.date
    return out
