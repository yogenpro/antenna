"""NYSE (XNYS) trading calendar utilities for scheduling and catch-up backfills."""

from __future__ import annotations

from datetime import date, datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

ET = ZoneInfo("America/New_York")
# Massive free-tier EOD grouped bars settle around 20:15 ET (01:15 UTC next day).
EOD_READY_ET = time(20, 30)


@lru_cache(maxsize=1)
def _xnys() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def is_trading_day(d: date | str) -> bool:
    ts = pd.Timestamp(d).normalize()
    return bool(_xnys().is_session(ts))


def trading_days_between(start_inclusive: date | str, end_inclusive: date | str) -> list[date]:
    s = pd.Timestamp(start_inclusive).normalize()
    e = pd.Timestamp(end_inclusive).normalize()
    if s > e:
        return []
    sessions = _xnys().sessions_in_range(s, e)
    return [ts.date() for ts in sessions]


def previous_trading_day(d: date | str) -> date:
    ts = pd.Timestamp(d).normalize()
    return _xnys().previous_session(ts).date()


def latest_completed_session(now_utc: datetime | None = None) -> date:
    """Return the most recent NYSE session whose EOD data should be published."""
    if now_utc is None:
        now_et = datetime.now(ET)
    else:
        now_et = now_utc.astimezone(ET)
    today = now_et.date()
    cal = _xnys()
    ts = pd.Timestamp(today)
    if cal.is_session(ts) and now_et.time() >= EOD_READY_ET:
        return today
    return cal.date_to_session(ts - pd.Timedelta(days=1), direction="previous").date()
