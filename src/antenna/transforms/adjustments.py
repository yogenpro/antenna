"""Cumulative post-cutoff split & dividend adjustment factor builder.

Eliminates any need to rewrite 27 years of immutable base/ Parquet files when a new split
or cash dividend occurs after base_cutoff_date (2026-10-29).

Factor definition for any ticker and date d:
- Let E_split(d) = {splits with ex-date t > d and t > base_cutoff_date}
- Let E_div(d)   = {cash/spinoff dividends with ex-date t > d and t > base_cutoff_date}
- cum_split_after(d) = prod_{t in E_split(d)} split_ratio_t
- cum_div_after(d)   = prod_{t in E_div(d)}   ((P_unadj(prev_session(t)) - div_unadj_t) / P_unadj(prev_session(t)))

Then:
- On base/ rows (d <= base_cutoff_date), which are already adjusted through base_cutoff_date:
    open/high/low/close *= 1 / cum_split_after(base_cutoff_date)
    volume              *= cum_split_after(base_cutoff_date)
    closeadj            *= cum_div_after(base_cutoff_date) / cum_split_after(base_cutoff_date)
    closeunadj          unchanged!
- On silver/ rows (d > base_cutoff_date), stored unadjusted:
    open/high/low/close = *_unadj / cum_split_after(d)
    volume              = volume_unadj * cum_split_after(d)
    closeadj            = close_unadj * cum_div_after(d) / cum_split_after(d)
    closeunadj          = close_unadj
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

FACTOR_COLUMNS = [
    "ticker",
    "valid_from",
    "valid_to",
    "cum_split_after",
    "cum_div_after",
]

SENTINEL_MIN_DATE = date(1900, 1, 1)
SENTINEL_MAX_DATE = date(2999, 12, 31)


def build_adjustment_factors(
    actions_ext: pd.DataFrame,
    unadj_closes: pd.DataFrame,
    *,
    base_cutoff_date: str = "2026-10-29",
) -> pd.DataFrame:
    """Build non-overlapping date-interval adjustment factor table per ticker.

    Parameters
    ----------
    actions_ext : DataFrame with columns [date, action, ticker, value_unadj]
    unadj_closes : DataFrame with columns [ticker, date, close_unadj] covering at least
        base_cutoff_date and all extension trading days (for prior-session unadj close lookup).
    """
    if actions_ext is None or actions_ext.empty:
        return pd.DataFrame(columns=FACTOR_COLUMNS)

    cutoff = date.fromisoformat(base_cutoff_date)
    act = actions_ext.copy()
    act["date"] = pd.to_datetime(act["date"]).dt.date
    act = act[
        (act["date"] > cutoff)
        & (act["action"].isin(["split", "dividend", "spinoffdividend"]))
        & act["value_unadj"].notna()
    ].copy()
    if act.empty:
        return pd.DataFrame(columns=FACTOR_COLUMNS)

    # Index unadjusted closes per ticker for fast prior-session lookup
    px_by_ticker: dict[str, tuple[list[date], list[float]]] = {}
    if unadj_closes is not None and not unadj_closes.empty:
        px = unadj_closes[["ticker", "date", "close_unadj"]].dropna().copy()
        px["date"] = pd.to_datetime(px["date"]).dt.date
        px = px.sort_values(["ticker", "date"])
        for t, grp in px.groupby("ticker", sort=False):
            px_by_ticker[str(t)] = (grp["date"].tolist(), grp["close_unadj"].astype(float).tolist())

    def _prev_unadj_close(ticker: str, ex_d: date) -> float | None:
        entry = px_by_ticker.get(ticker)
        if not entry:
            return None
        dates_l, closes_l = entry
        # Binary search for rightmost date strictly < ex_d
        lo, hi = 0, len(dates_l)
        while lo < hi:
            mid = (lo + hi) // 2
            if dates_l[mid] < ex_d:
                lo = mid + 1
            else:
                hi = mid
        pos = lo - 1
        if pos < 0:
            return None
        val = closes_l[pos]
        return val if np.isfinite(val) and val > 0 else None

    intervals: list[dict[str, object]] = []
    for ticker, grp in act.groupby("ticker", sort=True):
        t_str = str(ticker)
        # Aggregate events per ex-date
        event_dates = sorted(set(grp["date"].tolist()))
        per_date_split: dict[date, float] = {}
        per_date_div_factor: dict[date, float] = {}

        for ex_d in event_dates:
            sub = grp[grp["date"] == ex_d]
            sp_prod = 1.0
            for v in sub.loc[sub["action"] == "split", "value_unadj"]:
                fv = float(v)
                if np.isfinite(fv) and fv > 0:
                    sp_prod *= fv
            per_date_split[ex_d] = sp_prod

            div_sum = float(
                sub.loc[sub["action"].isin(["dividend", "spinoffdividend"]), "value_unadj"].sum()
            )
            if div_sum > 0:
                prev_c = _prev_unadj_close(t_str, ex_d)
                # If a split happens on the exact same day, align prev_c to post-split basis if div is post-split
                if prev_c is not None and prev_c > 0:
                    eff_prev = prev_c / sp_prod if sp_prod != 1.0 else prev_c
                    if eff_prev > div_sum:
                        per_date_div_factor[ex_d] = (eff_prev - div_sum) / eff_prev
                    else:
                        per_date_div_factor[ex_d] = 1.0
                else:
                    per_date_div_factor[ex_d] = 1.0
            else:
                per_date_div_factor[ex_d] = 1.0

        # Build backward cumulative factors across intervals:
        # Interval 0: [1900-01-01, ex_d[0] - 1d] -> gets ALL events
        # Interval k: [ex_d[k-1],  ex_d[k] - 1d] -> gets events k..n-1
        # Interval n: [ex_d[n-1],  2999-12-31]   -> gets 1.0, 1.0
        n_ev = len(event_dates)
        suffix_split = [1.0] * (n_ev + 1)
        suffix_div = [1.0] * (n_ev + 1)
        for i in range(n_ev - 1, -1, -1):
            d_i = event_dates[i]
            suffix_split[i] = suffix_split[i + 1] * per_date_split[d_i]
            suffix_div[i] = suffix_div[i + 1] * per_date_div_factor[d_i]

        for i in range(n_ev):
            v_from = SENTINEL_MIN_DATE if i == 0 else event_dates[i - 1]
            v_to = event_dates[i] - timedelta(days=1)
            if v_from <= v_to:
                intervals.append(
                    {
                        "ticker": t_str,
                        "valid_from": v_from,
                        "valid_to": v_to,
                        "cum_split_after": suffix_split[i],
                        "cum_div_after": suffix_div[i],
                    }
                )
        # Final identity tail [last_ex_date, 2999-12-31]
        intervals.append(
            {
                "ticker": t_str,
                "valid_from": event_dates[-1],
                "valid_to": SENTINEL_MAX_DATE,
                "cum_split_after": 1.0,
                "cum_div_after": 1.0,
            }
        )

    if not intervals:
        return pd.DataFrame(columns=FACTOR_COLUMNS)
    return pd.DataFrame(intervals, columns=FACTOR_COLUMNS)
