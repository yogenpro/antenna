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
    adjustment_factors: pd.DataFrame | None = None,
    base_cutoff_date: str = "2026-10-29",
    lastupdated: date | None = None,
) -> pd.DataFrame:
    """Compute Sharadar DAILY rows via point-in-time ASOF join of SEP prices to SF1 ART.

    When `adjustment_factors` is supplied, both `sep_prices.close` (unadjusted) and
    `sf1_art.sharesbas` (cutoff-adjusted for base rows <= base_cutoff_date, filing-date
    basis for silver rows > base_cutoff_date) are aligned to the latest split basis so
    marketcap/EV/valuation multiples stay completely smooth across post-cutoff stock splits.
    """
    if sep_prices is None or sep_prices.empty or sf1_art is None or sf1_art.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    upd = (lastupdated or date.today()).isoformat()
    con = duckdb.connect(":memory:")
    con.register("sep_in", sep_prices)
    con.register("sf1_in", sf1_art)

    if adjustment_factors is not None and not adjustment_factors.empty:
        con.register("factors_in", adjustment_factors)
        factors_cte = """
        adj_factors AS (
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(valid_from AS DATE) AS valid_from,
                CAST(valid_to AS DATE) AS valid_to,
                CAST(cum_split_after AS DOUBLE) AS cum_split_after
            FROM factors_in
        ),
        """
    else:
        factors_cte = """
        adj_factors AS (
            SELECT
                CAST(NULL AS VARCHAR) AS ticker,
                CAST(NULL AS DATE) AS valid_from,
                CAST(NULL AS DATE) AS valid_to,
                CAST(1.0 AS DOUBLE) AS cum_split_after
            WHERE FALSE
        ),
        """

    sql = f"""
        WITH {factors_cte}
        sep_clean AS (
            SELECT
                CAST(p.ticker AS VARCHAR) AS ticker,
                CAST(p.date AS DATE) AS date,
                CAST(p.close AS DOUBLE) / COALESCE(fp.cum_split_after, 1.0) AS close
            FROM sep_in p
            LEFT JOIN adj_factors fp
                ON CAST(p.ticker AS VARCHAR) = fp.ticker
               AND CAST(p.date AS DATE) >= fp.valid_from
               AND CAST(p.date AS DATE) <= fp.valid_to
            WHERE p.close IS NOT NULL AND p.close > 0
        ),
        art_raw AS (
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS sf1_date,
                CAST(reportperiod AS DATE) AS reportperiod,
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
            QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(ticker AS VARCHAR), CAST(date AS DATE) ORDER BY reportperiod DESC) = 1
        ),
        art_clean AS (
            SELECT
                a.ticker,
                a.sf1_date,
                a.sharesbas * COALESCE(ff.cum_split_after, 1.0) AS sharesbas,
                a.sharefactor,
                a.debtusd,
                a.cashnequsd,
                a.ebitusd,
                a.ebitdausd,
                a.equityusd,
                a.netinccmnusd,
                a.revenueusd
            FROM art_raw a
            LEFT JOIN adj_factors ff
                ON a.ticker = ff.ticker
               AND GREATEST(a.sf1_date, DATE '{base_cutoff_date}') >= ff.valid_from
               AND GREATEST(a.sf1_date, DATE '{base_cutoff_date}') <= ff.valid_to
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
