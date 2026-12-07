"""Gold layer: DuckDB virtual views exposing seamless 1998->today Sharadar-compatible tables,
plus consumer B2 sync (`pull`) and exact Sharadar Parquet / CSV-ZIP exporter (`export`).

Zero historical base/ files are ever mutated when post-cutoff splits or dividends occur:
adjustment_factors.parquet dynamically scales pre-event prices, volumes, dividends, and
SF1 per-share/share-count columns across the seam.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any

import duckdb

from antenna.storage import ObjectStore, sha256_file
from antenna.transforms.sf1 import SF1_COLUMNS

ALL_GOLD_TABLES = (
    "descriptions",
    "tickers",
    "actions",
    "events",
    "stocks",
    "funds",
    "daily",
    "fundamentals",
)

# SF1 columns adjusted by 1 / split_factor (per-share dollar metrics)
_SF1_DIV_SPLIT = frozenset({"eps", "epsdil", "epsusd", "dps", "bvps", "tbvps", "fcfps", "sps", "price"})
# SF1 columns adjusted by * split_factor (share counts)
_SF1_MUL_SPLIT = frozenset({"sharesbas", "shareswa", "shareswadil"})


def _q(path: Path | str) -> str:
    return str(path).replace("'", "''")


def pull_mirror(
    store: ObjectStore,
    local_dir: Path,
    *,
    snapshot_id: str = "sharadar-20261029",
    include_base: bool = True,
    base_years_from: int | None = None,
    progress_cb=None,
) -> dict[str, Any]:
    """Download/sync only changed base/ + silver/ Parquet objects verified by SHA-256."""
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0

    def _sync_one(rel_key: str, expected_sha: str | None) -> None:
        nonlocal downloaded, skipped
        dest = local_dir / rel_key
        if dest.is_file() and expected_sha and sha256_file(dest) == expected_sha:
            skipped += 1
            return
        if progress_cb:
            progress_cb(f"pulling {rel_key}")
        store.download_file(rel_key, dest, expected_sha256=expected_sha)
        downloaded += 1

    base_manifest_key = f"base/{snapshot_id}/base_manifest.json"
    if include_base and store.exists(base_manifest_key):
        bm = store.get_json(base_manifest_key)
        _sync_one(base_manifest_key, None)
        for _tbl, tinfo in bm.get("tables", {}).items():
            for finfo in tinfo.get("files", []):
                yr = finfo.get("year")
                if base_years_from is not None and yr is not None and int(yr) < base_years_from:
                    continue
                rel = f"base/{snapshot_id}/{finfo['path']}"
                _sync_one(rel, finfo.get("sha256"))

    if store.exists("manifest.json"):
        manifest = store.get_json("manifest.json")
        _sync_one("manifest.json", None)
        for rel, meta in (manifest.get("silver_files") or {}).items():
            _sync_one(rel, meta.get("sha256"))
    return {"downloaded": downloaded, "skipped": skipped, "local_dir": str(local_dir)}


class AntennaGoldReader:
    """DuckDB reader registering seamless Sharadar-compatible views over base/ + silver/."""

    def __init__(
        self,
        mirror_dir: Path,
        *,
        snapshot_id: str = "sharadar-20261029",
        base_cutoff_date: str = "2026-10-29",
    ) -> None:
        self.mirror_dir = Path(mirror_dir)
        self.base_dir = self.mirror_dir / "base" / snapshot_id
        self.silver_dir = self.mirror_dir / "silver"
        self.cutoff = base_cutoff_date
        self.con = duckdb.connect(":memory:")
        self._register_views()

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> AntennaGoldReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _glob_or_empty(self, pattern_dir: Path, glob_expr: str) -> list[Path]:
        if not pattern_dir.exists():
            return []
        return sorted(pattern_dir.glob(glob_expr))

    def _register_views(self) -> None:
        # 1. Adjustment factors table (may be empty if no post-cutoff splits/divs exist yet)
        factors_pq = self.silver_dir / "adjustment_factors.parquet"
        if factors_pq.is_file():
            self.con.execute(
                f"CREATE OR REPLACE VIEW _adj_factors AS SELECT * FROM read_parquet('{_q(factors_pq)}')"
            )
        else:
            self.con.execute(
                """
                CREATE OR REPLACE VIEW _adj_factors AS
                SELECT
                    CAST(NULL AS VARCHAR) AS ticker,
                    CAST(NULL AS DATE) AS valid_from,
                    CAST(NULL AS DATE) AS valid_to,
                    CAST(1.0 AS DOUBLE) AS cum_split_after,
                    CAST(1.0 AS DOUBLE) AS cum_div_after
                WHERE FALSE
                """
            )

        # Convenience cutoff factor (cumulative post-cutoff factor applied to all base/ rows <= cutoff)
        self.con.execute(
            f"""
            CREATE OR REPLACE VIEW _cutoff_factors AS
            SELECT ticker, cum_split_after, cum_div_after
            FROM _adj_factors
            WHERE valid_from <= DATE '{self.cutoff}' AND DATE '{self.cutoff}' <= valid_to
            """
        )

        # 2. descriptions (static from base)
        desc_pq = self.base_dir / "descriptions.parquet"
        if desc_pq.is_file():
            self.con.execute(
                f"CREATE OR REPLACE VIEW descriptions AS SELECT * FROM read_parquet('{_q(desc_pq)}')"
            )

        # 3. tickers (silver/tickers.parquet supersedes base/tickers.parquet when present)
        silver_tickers = self.silver_dir / "tickers.parquet"
        base_tickers = self.base_dir / "tickers.parquet"
        t_src = silver_tickers if silver_tickers.is_file() else base_tickers
        if t_src.is_file():
            self.con.execute(
                f"CREATE OR REPLACE VIEW tickers AS SELECT * FROM read_parquet('{_q(t_src)}')"
            )

        # 4. stocks (SEP) and funds (SFP)
        self._register_price_view("stocks", "SEP")
        self._register_price_view("funds", "SFP")

        # 5. actions (base dividends scaled by cutoff split factor + silver actions_ext scaled by date split factor)
        self._register_actions_view()

        # 6. events (base UNION ALL silver/events)
        self._register_union_view(
            "events",
            base_files=[self.base_dir / "events.parquet"] if (self.base_dir / "events.parquet").is_file() else [],
            silver_files=self._glob_or_empty(self.silver_dir / "events", "year=*.parquet"),
            cols="ticker, date, eventcodes",
        )

        # 7. daily (base/daily UNION ALL silver/daily — split-invariant ratios & USD millions)
        self._register_union_view(
            "daily",
            base_files=self._glob_or_empty(self.base_dir / "daily", "year=*.parquet"),
            silver_files=self._glob_or_empty(self.silver_dir / "daily", "year=*.parquet"),
            cols="ticker, date, lastupdated, ev, evebit, evebitda, marketcap, pb, pe, ps",
        )

        # 8. fundamentals (SF1 — split-adjust per-share & share-count columns seamlessly across cutoff)
        self._register_fundamentals_view()

    def _register_price_view(self, table_name: str, sharadar_table_code: str) -> None:
        base_files = self._glob_or_empty(self.base_dir / table_name, "year=*.parquet")
        silver_files = self._glob_or_empty(self.silver_dir / "prices_unadj", "year=*.parquet")
        parts: list[str] = []

        if base_files:
            glob_p = _q(self.base_dir / table_name / "year=*.parquet")
            parts.append(
                f"""
                SELECT
                    b.ticker,
                    b.date,
                    b.open / COALESCE(f.cum_split_after, 1.0) AS open,
                    b.high / COALESCE(f.cum_split_after, 1.0) AS high,
                    b.low / COALESCE(f.cum_split_after, 1.0) AS low,
                    b.close / COALESCE(f.cum_split_after, 1.0) AS close,
                    b.volume * COALESCE(f.cum_split_after, 1.0) AS volume,
                    b.closeadj * COALESCE(f.cum_div_after, 1.0) / COALESCE(f.cum_split_after, 1.0) AS closeadj,
                    b.closeunadj,
                    b.lastupdated
                FROM read_parquet('{glob_p}') b
                LEFT JOIN _cutoff_factors f ON b.ticker = f.ticker
                WHERE b.date <= DATE '{self.cutoff}'
                """
            )

        if silver_files:
            glob_s = _q(self.silver_dir / "prices_unadj" / "year=*.parquet")
            parts.append(
                f"""
                SELECT
                    s.ticker,
                    s.date,
                    s.open_unadj / COALESCE(f.cum_split_after, 1.0) AS open,
                    s.high_unadj / COALESCE(f.cum_split_after, 1.0) AS high,
                    s.low_unadj / COALESCE(f.cum_split_after, 1.0) AS low,
                    s.close_unadj / COALESCE(f.cum_split_after, 1.0) AS close,
                    s.volume_unadj * COALESCE(f.cum_split_after, 1.0) AS volume,
                    s.close_unadj * COALESCE(f.cum_div_after, 1.0) / COALESCE(f.cum_split_after, 1.0) AS closeadj,
                    s.close_unadj AS closeunadj,
                    s.lastupdated
                FROM read_parquet('{glob_s}') s
                LEFT JOIN _adj_factors f
                    ON s.ticker = f.ticker AND s.date >= f.valid_from AND s.date <= f.valid_to
                WHERE s.date > DATE '{self.cutoff}'
                  AND s.asset_table = '{sharadar_table_code}'
                """
            )

        if parts:
            self.con.execute(f"CREATE OR REPLACE VIEW {table_name} AS " + " UNION ALL ".join(parts))

    def _register_actions_view(self) -> None:
        base_pq = self.base_dir / "actions.parquet"
        silver_pq = self.silver_dir / "actions_ext.parquet"
        parts: list[str] = []

        if base_pq.is_file():
            parts.append(
                f"""
                SELECT
                    a.date,
                    a.action,
                    a.ticker,
                    a.name,
                    CASE
                        WHEN a.action IN ('dividend', 'spinoffdividend') AND a.value IS NOT NULL
                        THEN a.value / COALESCE(f.cum_split_after, 1.0)
                        ELSE a.value
                    END AS value,
                    a.contraticker,
                    a.contraname
                FROM read_parquet('{_q(base_pq)}') a
                LEFT JOIN _cutoff_factors f ON a.ticker = f.ticker
                WHERE a.date <= DATE '{self.cutoff}'
                """
            )

        if silver_pq.is_file():
            parts.append(
                f"""
                SELECT
                    a.date,
                    a.action,
                    a.ticker,
                    a.name,
                    CASE
                        WHEN a.action IN ('dividend', 'spinoffdividend') AND a.value_unadj IS NOT NULL
                        THEN a.value_unadj / COALESCE(f.cum_split_after, 1.0)
                        ELSE a.value_unadj
                    END AS value,
                    a.contraticker,
                    a.contraname
                FROM read_parquet('{_q(silver_pq)}') a
                LEFT JOIN _adj_factors f
                    ON a.ticker = f.ticker AND a.date >= f.valid_from AND a.date <= f.valid_to
                WHERE a.date > DATE '{self.cutoff}'
                """
            )

        if parts:
            self.con.execute("CREATE OR REPLACE VIEW actions AS " + " UNION ALL ".join(parts))

    def _register_union_view(
        self,
        name: str,
        *,
        base_files: list[Path],
        silver_files: list[Path],
        cols: str,
    ) -> None:
        parts: list[str] = []
        if base_files:
            if len(base_files) == 1 and base_files[0].name == f"{name}.parquet":
                src = _q(base_files[0])
            else:
                src = _q(base_files[0].parent / "year=*.parquet")
            parts.append(f"SELECT {cols} FROM read_parquet('{src}') WHERE date <= DATE '{self.cutoff}'")
        if silver_files:
            src_s = _q(silver_files[0].parent / "year=*.parquet")
            parts.append(f"SELECT {cols} FROM read_parquet('{src_s}') WHERE date > DATE '{self.cutoff}'")
        if parts:
            self.con.execute(f"CREATE OR REPLACE VIEW {name} AS " + " UNION ALL ".join(parts))

    def _register_fundamentals_view(self) -> None:
        base_files = self._glob_or_empty(self.base_dir / "fundamentals", "year=*.parquet")
        silver_files = self._glob_or_empty(self.silver_dir / "fundamentals", "year=*.parquet")

        def _sf1_select(alias: str, factor_alias: str) -> str:
            exprs = []
            for col in SF1_COLUMNS:
                if col in _SF1_DIV_SPLIT:
                    exprs.append(f"{alias}.{col} / COALESCE({factor_alias}.cum_split_after, 1.0) AS {col}")
                elif col in _SF1_MUL_SPLIT:
                    exprs.append(f"{alias}.{col} * COALESCE({factor_alias}.cum_split_after, 1.0) AS {col}")
                else:
                    exprs.append(f"{alias}.{col}")
            return ", ".join(exprs)

        parts: list[str] = []
        if base_files:
            glob_b = _q(self.base_dir / "fundamentals" / "year=*.parquet")
            parts.append(
                f"""
                SELECT {_sf1_select('b', 'f')}, 0 AS _src_prio
                FROM read_parquet('{glob_b}') b
                LEFT JOIN _cutoff_factors f ON b.ticker = f.ticker
                WHERE b.date <= DATE '{self.cutoff}'
                """
            )
        if silver_files:
            glob_s = _q(self.silver_dir / "fundamentals" / "year=*.parquet")
            parts.append(
                f"""
                SELECT {_sf1_select('s', 'f')}, 1 AS _src_prio
                FROM read_parquet('{glob_s}') s
                LEFT JOIN _adj_factors f
                    ON s.ticker = f.ticker AND s.date >= f.valid_from AND s.date <= f.valid_to
                WHERE (s.dimension LIKE 'AR%' AND s.date > DATE '{self.cutoff}')
                   OR s.dimension LIKE 'MR%'
                """
            )
        if parts:
            union_sql = " UNION ALL ".join(parts)
            self.con.execute(
                f"""
                CREATE OR REPLACE VIEW fundamentals AS
                SELECT * EXCLUDE (_src_prio)
                FROM ({union_sql}) u
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY ticker, dimension, date, reportperiod
                    ORDER BY _src_prio DESC
                ) = 1
                """
            )

    def query(self, sql: str):
        return self.con.execute(sql).df()

    def export_tables(
        self,
        out_dir: Path,
        *,
        fmt: str = "parquet",
        tables: tuple[str, ...] = ALL_GOLD_TABLES,
        start_date: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Export seamless Gold views to Parquet or Sharadar-identical CSV/ZIP files."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        existing_views = {
            r[0]
            for r in self.con.execute("SHOW TABLES").fetchall()
        }
        results: dict[str, dict[str, Any]] = {}
        dated_tables = {"stocks", "funds", "daily", "fundamentals", "actions", "events"}

        for tbl in tables:
            if tbl not in existing_views:
                continue
            where = (
                f"WHERE date >= DATE '{start_date}'"
                if (start_date and tbl in dated_tables)
                else ""
            )
            order = "ORDER BY ticker, date" if tbl in ("stocks", "funds", "daily", "events") else (
                "ORDER BY date DESC, ticker" if tbl == "actions" else ""
            )
            if fmt == "parquet":
                dst = out_dir / f"{tbl}.parquet"
                self.con.execute(
                    f"COPY (SELECT * FROM {tbl} {where} {order}) "
                    f"TO '{_q(dst)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                cnt = int(self.con.execute(f"SELECT COUNT(*) FROM read_parquet('{_q(dst)}')").fetchone()[0])
                results[tbl] = {"file": str(dst), "rows": cnt, "bytes": dst.stat().st_size}
            elif fmt == "csv-zip":
                tbl_dir = out_dir / tbl
                tbl_dir.mkdir(parents=True, exist_ok=True)
                zip_dst = tbl_dir / "archive.zip"
                with tempfile.TemporaryDirectory(prefix=f"antenna-exp-{tbl}-") as tmp_s:
                    csv_path = Path(tmp_s) / f"{tbl}.csv"
                    self.con.execute(
                        f"COPY (SELECT * FROM {tbl} {where} {order}) "
                        f"TO '{_q(csv_path)}' (HEADER, DELIMITER ',', NULL '')"
                    )
                    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                        zf.write(csv_path, arcname=f"{tbl}.csv")
                cnt = int(self.con.execute(f"SELECT COUNT(*) FROM {tbl} {where}").fetchone()[0])
                results[tbl] = {"file": str(zip_dst), "rows": cnt, "bytes": zip_dst.stat().st_size}
            else:
                raise ValueError(f"Unsupported export format: {fmt}")
        return results
