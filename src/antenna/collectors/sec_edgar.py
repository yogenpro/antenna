"""Official SEC EDGAR REST client with strict fair-access rate limiting (<= 7 req/s).

Supports both:
- Incremental daily discovery via quarterly master.idx (only ~20-200 CIKs/day!)
- Individual CIK submissions & companyfacts fetches (used nightly on rn)
- Streaming from bulk companyfacts.zip / submissions.zip (optional for one-time calibration)
"""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
import pandas as pd

FUNDAMENTAL_FORMS = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A"})
EVENT_FORMS = frozenset(
    {
        "8-K",
        "8-K/A",
        "SC 13G",
        "SC 13G/A",
        "SC 13D",
        "SC 13D/A",
        "NT 10-K",
        "NT 10-Q",
        "NT 10-K/A",
        "NT 10-Q/A",
        "SC TO-T",
        "SC TO-I",
        "SC TO-C",
        "SC TO-T/A",
        "SC TO-I/A",
        "25",
        "25-NSE",
    }
)


@dataclass(frozen=True)
class MasterIndexDelta:
    fundamental_ciks: set[int]
    event_ciks: set[int]
    delisting_ciks: set[int]
    total_rows_scanned: int


class _SecRateLimiter:
    def __init__(self, rate_per_sec: float = 7.0) -> None:
        self.min_interval = 1.0 / max(0.5, min(rate_per_sec, 9.5))
        self._lock = Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self._last)
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


def _quarters_between(start_d: date, end_d: date) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, q = start_d.year, (start_d.month - 1) // 3 + 1
    ey, eq = end_d.year, (end_d.month - 1) // 3 + 1
    while (y, q) <= (ey, eq):
        out.append((y, q))
        q += 1
        if q > 4:
            q = 1
            y += 1
    return out


class SecEdgarClient:
    """Rate-limited, disk-cacheable SEC EDGAR client."""

    def __init__(
        self,
        user_agent: str,
        *,
        cache_dir: Path | None = None,
        rate_per_sec: float = 7.0,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            (self.cache_dir / "submissions").mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "companyfacts").mkdir(parents=True, exist_ok=True)
        self._headers = {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self._limiter = _SecRateLimiter(rate_per_sec)
        self._client = httpx.Client(
            headers=self._headers,
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> SecEdgarClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get(self, url: str, retries: int = 4) -> httpx.Response:
        for attempt in range(retries):
            self._limiter.wait()
            try:
                resp = self._client.get(url)
                if resp.status_code in (200, 404):
                    return resp
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
            except httpx.HTTPError:
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"SEC EDGAR retries exhausted for {url}")

    def fetch_company_tickers_exchange(self) -> pd.DataFrame:
        resp = self._get("https://www.sec.gov/files/company_tickers_exchange.json")
        resp.raise_for_status()
        raw = resp.json()
        df = pd.DataFrame(raw["data"], columns=raw["fields"])
        df["cik"] = df["cik"].astype(int)
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper().str.replace("-", ".", regex=False)
        df["exchange"] = df["exchange"].fillna("").astype(str).str.strip()
        return df

    def fetch_master_idx_delta(
        self,
        since_date: date | str,
        until_date: date | str | None = None,
    ) -> MasterIndexDelta:
        start_d = since_date if isinstance(since_date, date) else date.fromisoformat(str(since_date)[:10])
        end_d = (
            until_date
            if isinstance(until_date, date)
            else (date.fromisoformat(str(until_date)[:10]) if until_date else date.today())
        )
        start_s, end_s = start_d.isoformat(), end_d.isoformat()

        fund_ciks: set[int] = set()
        ev_ciks: set[int] = set()
        delist_ciks: set[int] = set()
        scanned = 0

        for yr, qtr in _quarters_between(start_d, end_d):
            url = f"https://www.sec.gov/Archives/edgar/full-index/{yr}/QTR{qtr}/master.idx"
            resp = self._get(url)
            if resp.status_code != 200:
                continue
            for line in resp.text.splitlines():
                parts = line.split("|")
                if len(parts) != 5:
                    continue
                cik_s, _, form_s, filed_s, _ = parts
                filed = filed_s.strip()
                if filed < start_s or filed > end_s:
                    continue
                scanned += 1
                form = form_s.strip()
                try:
                    cik = int(cik_s.strip())
                except ValueError:
                    continue
                if form in FUNDAMENTAL_FORMS:
                    fund_ciks.add(cik)
                if form in EVENT_FORMS:
                    ev_ciks.add(cik)
                if form in ("25", "25-NSE"):
                    delist_ciks.add(cik)
        return MasterIndexDelta(
            fundamental_ciks=fund_ciks,
            event_ciks=ev_ciks,
            delisting_ciks=delist_ciks,
            total_rows_scanned=scanned,
        )

    def fetch_submissions(
        self,
        cik: int,
        *,
        use_cache: bool = True,
        force: bool = False,
        history_since: str | None = None,
    ) -> dict[str, Any] | None:
        cache_path = (
            self.cache_dir / "submissions" / f"CIK{cik:010d}.json"
            if self.cache_dir is not None
            else None
        )
        if use_cache and not force and cache_path is not None and cache_path.is_file():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            resp = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            if resp.status_code == 404:
                return None
            text = resp.text
            if cache_path is not None:
                cache_path.write_text(text, encoding="utf-8")
            data = json.loads(text)

        # For mega-filers (e.g. JPM/BAC/GS with >1000 424B2 filings/yr), load older overflow
        # pages when history_since predates the oldest date in filings.recent!
        if history_since and isinstance(data, dict):
            filings = data.get("filings") or {}
            recent = filings.get("recent") or {}
            dates = recent.get("filingDate") or []
            if dates and min(dates) > history_since:
                extra_pages = []
                for fmeta in filings.get("files") or []:
                    fname = fmeta.get("name")
                    f_to = str(fmeta.get("filingTo") or "9999-99-99")
                    if not fname or f_to < history_since:
                        continue
                    ep = (
                        self.cache_dir / "submissions" / fname
                        if self.cache_dir is not None
                        else None
                    )
                    if use_cache and not force and ep is not None and ep.is_file():
                        extra = json.loads(ep.read_text(encoding="utf-8"))
                    else:
                        er = self._get(f"https://data.sec.gov/submissions/{fname}")
                        if er.status_code != 200:
                            continue
                        if ep is not None:
                            ep.write_text(er.text, encoding="utf-8")
                        extra = er.json()
                    extra_pages.append(extra)
                    f_from = str(fmeta.get("filingFrom") or "")
                    if f_from and f_from <= history_since:
                        break
                if extra_pages:
                    data = dict(data)
                    data["_extra_filings"] = extra_pages
        return data

    def fetch_companyfacts(self, cik: int, *, use_cache: bool = True, force: bool = False) -> dict[str, Any] | None:
        cache_path = (
            self.cache_dir / "companyfacts" / f"CIK{cik:010d}.json"
            if self.cache_dir is not None
            else None
        )
        if use_cache and not force and cache_path is not None and cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        resp = self._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        if resp.status_code == 404:
            return None
        text = resp.text
        if cache_path is not None:
            cache_path.write_text(text, encoding="utf-8")
        return json.loads(text)

    def download_bulk_zip(self, kind: str, dest: Path) -> Path:
        """Stream nightly SEC bulk submissions.zip or companyfacts.zip to disk."""
        urls = {
            "submissions": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
            "companyfacts": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
        }
        if kind not in urls:
            raise ValueError(f"Unknown SEC bulk zip kind: {kind}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".zip.part")
        self._limiter.wait()
        with self._client.stream("GET", urls[kind]) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        tmp.replace(dest)
        return dest


def load_cik_from_bulk_zip(zip_path: Path, cik: int) -> dict[str, Any] | None:
    """Read a single CIK JSON directly out of companyfacts.zip or submissions.zip."""
    member = f"CIK{cik:010d}.json"
    with zipfile.ZipFile(zip_path) as zf:
        try:
            with zf.open(member) as f:
                return json.loads(f.read().decode("utf-8"))
        except KeyError:
            return None
