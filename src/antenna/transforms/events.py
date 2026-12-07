"""SEC EDGAR submissions -> Sharadar EVENTS table mapper (exact 37 EVENTCODES)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

# Exact Sharadar EVENTCODES table from descriptions.csv
VALID_EVENTCODES = frozenset(
    {
        11, 12, 13, 14, 15,
        21, 22, 23, 24, 25, 26,
        31, 32, 33, 34, 35, 36, 37,
        40, 41, 42,
        51, 52, 53, 54, 55, 56, 57, 58,
        61, 62, 63, 64, 65,
        71, 81, 91,
    }
)

FORM_TO_EVENTCODE: dict[str, int] = {
    "SC 13G": 34,
    "SC 13G/A": 34,
    "SCHEDULE 13G": 34,
    "SCHEDULE 13G/A": 34,
    "SC 13D": 35,
    "SC 13D/A": 35,
    "SCHEDULE 13D": 35,
    "SCHEDULE 13D/A": 35,
    "NT 10-K": 36,
    "NT 10-K/A": 36,
    "NT 10-Q": 36,
    "NT 10-Q/A": 36,
    "SC TO-T": 37,
    "SC TO-T/A": 37,
    "SC TO-I": 37,
    "SC TO-I/A": 37,
    "SC TO-C": 37,
}


def map_8k_item_to_code(item_str: str) -> int | None:
    """Convert SEC 8-K item notation ('2.02', '5.02', '9.01') -> Sharadar int code (22, 52, 91)."""
    s = str(item_str or "").strip()
    if "." not in s:
        return None
    parts = s.split(".", 1)
    try:
        major = int(parts[0])
        minor = int(parts[1])
    except ValueError:
        return None
    if minor >= 10:
        return None
    code = major * 10 + minor
    return code if code in VALID_EVENTCODES else None


def extract_events_from_submissions(
    ticker: str,
    submissions: dict[str, Any],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Extract Sharadar-format EVENTS rows (ticker, date, eventcodes) from one CIK submissions JSON."""
    recent = (submissions.get("filings") or {}).get("recent") or {}
    blocks = [recent] + list(submissions.get("_extra_filings") or [])

    by_date: dict[str, set[int]] = defaultdict(set)
    for blk in blocks:
        forms = blk.get("form") or []
        dates = blk.get("filingDate") or []
        items_list = blk.get("items") or []
        n = min(len(forms), len(dates))
        for i in range(n):
            f_date = str(dates[i] or "")[:10]
            if not f_date:
                continue
            if start_date and f_date < start_date:
                continue
            if end_date and f_date > end_date:
                continue
            form = str(forms[i] or "").strip().upper()
            if form in ("8-K", "8-K/A"):
                raw_items = items_list[i] if i < len(items_list) else []
                if isinstance(raw_items, str):
                    raw_items = [x.strip() for x in raw_items.split(",") if x.strip()]
                for item in raw_items or []:
                    code = map_8k_item_to_code(item)
                    if code is not None:
                        by_date[f_date].add(code)
            elif form in FORM_TO_EVENTCODE:
                by_date[f_date].add(FORM_TO_EVENTCODE[form])

    if not by_date:
        return pd.DataFrame(columns=["ticker", "date", "eventcodes"])

    rows = [
        {
            "ticker": ticker,
            "date": pd.Timestamp(d).date(),
            "eventcodes": "|".join(str(c) for c in sorted(codes)),
        }
        for d, codes in sorted(by_date.items())
    ]
    return pd.DataFrame(rows, columns=["ticker", "date", "eventcodes"])
