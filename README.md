# Antenna

Self-hosted, Sharadar-compatible US market data extension pipeline built on free public & API sources, backed by S3-compatible object storage (Backblaze B2 / Cloudflare R2), and packaged as a hardened non-root Docker image for VPS systemd-timer execution.

## Architecture

Antenna treats an immutable historical Sharadar base snapshot (`base/<snapshot_id>/`, e.g. through `2026-10-29`) as read-only and layers daily self-collected unadjusted market data (`bronze/` + `silver/`) cleanly on top:

- **Bronze (append-only raw daily landings):**
  - Massive / Polygon `Stocks Basic` grouped daily OHLCV (`adjusted=false`, SIP consolidated, 1 request/day)
  - Nasdaq Trader `nasdaqlisted.txt` + `otherlisted.txt` daily symbol directories
  - Massive + Alpaca corporate actions (splits, dividends, mergers, spinoffs, name/ticker changes)
- **Silver (incremental year-partitioned Parquet):**
  - `prices_unadj/year=YYYY.parquet` (`SEP` + `SFP`)
  - `actions_ext.parquet` + `adjustment_factors.parquet` (cumulative post-cutoff split & dividend factors)
  - `tickers.parquet` (entity master preserving Sharadar `permaticker` IDs and handling ticker recycling)
  - `events/year=YYYY.parquet` (SEC EDGAR 8-K, SC 13D/13G, NT 10-K/Q, SC TO mapped to exact Sharadar `EVENTCODES`)
  - `fundamentals/year=YYYY.parquet` (US Domestic `10-K`/`10-Q` core `SF1` across `ARQ/ART/ARY/MRQ/MRT/MRY`)
  - `daily/year=YYYY.parquet` (derived `marketcap`, `ev`, `pe`, `pb`, `ps`, `evebit`, `evebitda`)
- **Gold (zero-rewrite DuckDB views & exporter):**
  - Dynamically applies `adjustment_factors.parquet` across both `base/` and `silver/` so `open/high/low/close/volume/closeadj`, `actions` dividends, and `SF1` per-share/share-count columns stay retroactively consistent across all history without ever rewriting historical `base/` files.
  - Exportable on demand to Parquet or Sharadar-schema `CSV/ZIP` archives.

## Local Setup & CLI

Store credentials **outside** this repository (e.g. `~/.config/antenna/`, `chmod 700` dir, `chmod 600` files):

- `b2.json`: `{"application_key_id": "...", "application_key": "..."}`
- `providers.json`: `{"massive_api_key": "...", "alpaca_api_key_id": "...", "alpaca_api_secret_key": "..."}`
- `config.json`: non-secret S3 endpoint/region/bucket/prefix + SEC EDGAR `User-Agent`

```bash
uv sync --extra dev
uv run pytest
uv run antenna verify
uv run antenna sync
uv run antenna pull --dest /path/to/local/mirror
uv run antenna export --mirror /path/to/local/mirror --out /path/to/export --format parquet
```

## Container Runtime

Designed for rootless read-only execution (`65532:65532`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges:true`, zero listening ports). Local `/data` is strictly an ephemeral cache with bounded disk budget and host free-space floor; wiping `/data` rehydrates cleanly from object storage on the next run.

## Publishing

Pushing a `vX.Y.Z` tag triggers `.github/workflows/publish.yml`, which runs ruff and pytest, publishes the `linux/amd64` container image to `ghcr.io/yogenpro/antenna`, and signs the digest with keyless Cosign OIDC. Once publication succeeds, an isolated `release` job (scoped to `contents: write` only) automatically creates the matching GitHub Release with generated notes and the immutable image digest without overwriting pre-existing releases or demoting a newer `Latest` release.
