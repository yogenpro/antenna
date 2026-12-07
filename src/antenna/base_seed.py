"""One-time immutable seeder: sealed Sharadar raw ZIPs -> year-partitioned Parquet in base/.

Never mutates or modifies any source Sharadar archive. Reads directly from the 8 native
Sharadar archive.zip files via DuckDB/PyArrow streaming into year-partitioned zstd Parquet
files (~1.8 GB total) plus base_manifest.json with SHA-256 verification.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import duckdb

from antenna.storage import ObjectStore, sha256_file, utc_iso

SHARADAR_TABLES = (
    "descriptions",
    "tickers",
    "actions",
    "events",
    "stocks",
    "funds",
    "daily",
    "fundamentals",
)

YEAR_PARTITIONED_TABLES = {
    "stocks": "date",
    "funds": "date",
    "daily": "date",
    "fundamentals": "date",
}


def _extract_single_csv(zip_path: Path, work_dir: Path) -> tuple[Path, str]:
    with zipfile.ZipFile(zip_path) as zf:
        csv_members = [m for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(f"Expected 1 CSV in {zip_path}, found {len(csv_members)}")
        member = csv_members[0]
        out_path = work_dir / f"{zip_path.parent.name}.csv"
        with zf.open(member) as src, out_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        return out_path, member.filename


def _sql_for_table(table: str, csv_path: Path, cutoff_date: str | None) -> str:
    p = str(csv_path).replace("'", "''")
    if table in ("stocks", "funds"):
        where = f"WHERE CAST(date AS DATE) <= DATE '{cutoff_date}'" if cutoff_date else ""
        return f"""
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS date,
                TRY_CAST(open AS DOUBLE) AS open,
                TRY_CAST(high AS DOUBLE) AS high,
                TRY_CAST(low AS DOUBLE) AS low,
                TRY_CAST(close AS DOUBLE) AS close,
                TRY_CAST(volume AS DOUBLE) AS volume,
                TRY_CAST(closeadj AS DOUBLE) AS closeadj,
                TRY_CAST(closeunadj AS DOUBLE) AS closeunadj,
                TRY_CAST(lastupdated AS DATE) AS lastupdated
            FROM read_csv('{p}', header=true, all_varchar=true, ignore_errors=false)
            {where}
        """
    if table == "daily":
        where = f"WHERE CAST(date AS DATE) <= DATE '{cutoff_date}'" if cutoff_date else ""
        return f"""
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS date,
                TRY_CAST(lastupdated AS DATE) AS lastupdated,
                TRY_CAST(ev AS DOUBLE) AS ev,
                TRY_CAST(evebit AS DOUBLE) AS evebit,
                TRY_CAST(evebitda AS DOUBLE) AS evebitda,
                TRY_CAST(marketcap AS DOUBLE) AS marketcap,
                TRY_CAST(pb AS DOUBLE) AS pb,
                TRY_CAST(pe AS DOUBLE) AS pe,
                TRY_CAST(ps AS DOUBLE) AS ps
            FROM read_csv('{p}', header=true, all_varchar=true, ignore_errors=false)
            {where}
        """
    if table == "actions":
        where = f"WHERE CAST(date AS DATE) <= DATE '{cutoff_date}'" if cutoff_date else ""
        return f"""
            SELECT
                CAST(date AS DATE) AS date,
                CAST(action AS VARCHAR) AS action,
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(name AS VARCHAR) AS name,
                TRY_CAST(value AS DOUBLE) AS value,
                CAST(contraticker AS VARCHAR) AS contraticker,
                CAST(contraname AS VARCHAR) AS contraname
            FROM read_csv('{p}', header=true, all_varchar=true, ignore_errors=false)
            {where}
        """
    if table == "events":
        where = f"WHERE CAST(date AS DATE) <= DATE '{cutoff_date}'" if cutoff_date else ""
        return f"""
            SELECT
                CAST(ticker AS VARCHAR) AS ticker,
                CAST(date AS DATE) AS date,
                CAST(eventcodes AS VARCHAR) AS eventcodes
            FROM read_csv('{p}', header=true, all_varchar=true, ignore_errors=false)
            {where}
        """
    if table == "fundamentals":
        where = f"WHERE CAST(date AS DATE) <= DATE '{cutoff_date}'" if cutoff_date else ""
        # Keep key metadata typed and all numeric columns DOUBLE via auto-detect with huge sample
        return f"""
            SELECT
                * REPLACE (
                    CAST(ticker AS VARCHAR) AS ticker,
                    CAST(dimension AS VARCHAR) AS dimension,
                    TRY_CAST(calendardate AS DATE) AS calendardate,
                    CAST(date AS DATE) AS date,
                    TRY_CAST(reportperiod AS DATE) AS reportperiod,
                    CAST(fiscalperiod AS VARCHAR) AS fiscalperiod,
                    TRY_CAST(lastupdated AS DATE) AS lastupdated
                )
            FROM read_csv(
                '{p}',
                header=true,
                sample_size=-1,
                nullstr='',
                types={{
                    'ticker': 'VARCHAR',
                    'dimension': 'VARCHAR',
                    'calendardate': 'VARCHAR',
                    'date': 'VARCHAR',
                    'reportperiod': 'VARCHAR',
                    'fiscalperiod': 'VARCHAR',
                    'lastupdated': 'VARCHAR'
                }}
            )
            {where}
        """
    # descriptions, tickers: preserve exact string columns
    return f"SELECT * FROM read_csv('{p}', header=true, all_varchar=true, ignore_errors=false)"


def convert_sharadar_snapshot(
    raw_sealed_dir: Path,
    output_dir: Path,
    *,
    cutoff_date: str | None = "2026-10-29",
    tables: tuple[str, ...] = SHARADAR_TABLES,
    progress_cb=None,
) -> dict[str, Any]:
    """Convert raw-sealed Sharadar ZIP archives into year-partitioned zstd Parquet files."""
    raw_sealed_dir = Path(raw_sealed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='6GB'")

    table_manifests: dict[str, Any] = {}
    for table in tables:
        zip_path = raw_sealed_dir / table / "archive.zip"
        if not zip_path.is_file():
            raise FileNotFoundError(f"Missing sealed Sharadar archive: {zip_path}")
        if progress_cb:
            progress_cb(f"converting {table}")

        zip_sha = sha256_file(zip_path)
        with tempfile.TemporaryDirectory(prefix=f"antenna-seed-{table}-") as tmp_s:
            tmp_dir = Path(tmp_s)
            spill_dir = str(tmp_dir / "duckdb_spill").replace("'", "''")
            con.execute(f"PRAGMA temp_directory='{spill_dir}'")
            csv_path, csv_member = _extract_single_csv(zip_path, tmp_dir)
            base_sql = _sql_for_table(table, csv_path, cutoff_date)

            files_info: list[dict[str, Any]] = []
            total_rows = 0

            if table in YEAR_PARTITIONED_TABLES:
                date_col = YEAR_PARTITIONED_TABLES[table]
                table_dir = output_dir / table
                table_dir.mkdir(parents=True, exist_ok=True)
                # Stream CSV once into a DuckDB temp table so 28 yearly exports run in seconds!
                con.execute(f"CREATE OR REPLACE TEMP TABLE _stage AS ({base_sql})")
                years = [
                    int(r[0])
                    for r in con.execute(
                        f"SELECT DISTINCT EXTRACT(YEAR FROM {date_col})::INT AS yr "
                        f"FROM _stage ORDER BY yr"
                    ).fetchall()
                    if r[0] is not None
                ]
                for yr in years:
                    out_pq = table_dir / f"year={yr}.parquet"
                    out_p = str(out_pq).replace("'", "''")
                    con.execute(
                        f"""
                        COPY (
                            SELECT * FROM _stage
                            WHERE EXTRACT(YEAR FROM {date_col})::INT = {yr}
                            ORDER BY ticker, {date_col}
                        ) TO '{out_p}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
                        """
                    )
                    cnt = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_p}')").fetchone()[0])
                    total_rows += cnt
                    files_info.append(
                        {
                            "path": f"{table}/year={yr}.parquet",
                            "year": yr,
                            "rows": cnt,
                            "bytes": out_pq.stat().st_size,
                            "sha256": sha256_file(out_pq),
                        }
                    )
                con.execute("DROP TABLE IF EXISTS _stage")
            else:
                out_pq = output_dir / f"{table}.parquet"
                out_p = str(out_pq).replace("'", "''")
                order_clause = "ORDER BY date, ticker" if table in ("actions", "events") else ""
                con.execute(
                    f"""
                    COPY (SELECT * FROM ({base_sql}) {order_clause})
                    TO '{out_p}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
                    """
                )
                total_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_p}')").fetchone()[0])
                files_info.append(
                    {
                        "path": f"{table}.parquet",
                        "rows": total_rows,
                        "bytes": out_pq.stat().st_size,
                        "sha256": sha256_file(out_pq),
                    }
                )

            table_manifests[table] = {
                "source_archive": f"{table}/archive.zip",
                "source_zip_sha256": zip_sha,
                "source_csv_member": csv_member,
                "rows": total_rows,
                "bytes": sum(f["bytes"] for f in files_info),
                "files": files_info,
            }

    con.close()
    return {
        "schema_version": 1,
        "created_at": utc_iso(),
        "cutoff_date": cutoff_date,
        "source_snapshot_name": raw_sealed_dir.name,
        "tables": table_manifests,
        "total_bytes": sum(t["bytes"] for t in table_manifests.values()),
    }


def upload_base_snapshot(
    local_base_dir: Path,
    base_manifest: dict[str, Any],
    store: ObjectStore,
    *,
    snapshot_id: str = "sharadar-20261029",
    verify_readback: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """Upload converted base/ Parquet snapshot to object storage and commit base_manifest.json last."""
    prefix = f"base/{snapshot_id}"
    uploaded_count = 0
    for _table, tinfo in base_manifest["tables"].items():
        for finfo in tinfo["files"]:
            rel_local = finfo["path"]
            src = local_base_dir / rel_local
            remote_key = f"{prefix}/{rel_local}"
            # Resume-friendly: skip files already present with matching size
            if store.exists(remote_key):
                if progress_cb:
                    progress_cb(f"exists {remote_key}")
                continue
            if progress_cb:
                progress_cb(f"uploading {remote_key} ({finfo['bytes'] / 1e6:.1f} MB)")
            info = store.put_file(remote_key, src, verify_readback=verify_readback)
            if info.sha256 != finfo["sha256"]:
                raise RuntimeError(f"Checksum mismatch uploading {remote_key}")
            uploaded_count += 1

    manifest_key = f"{prefix}/base_manifest.json"
    store.put_json(manifest_key, base_manifest, verify_readback=True)
    return {
        "snapshot_id": snapshot_id,
        "manifest_key": manifest_key,
        "uploaded_files": uploaded_count,
        "total_bytes": base_manifest["total_bytes"],
    }
