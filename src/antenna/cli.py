"""Command-line interface for Antenna."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from antenna import __version__
from antenna.base_seed import convert_sharadar_snapshot, upload_base_snapshot
from antenna.calibrate import (
    calibrate_actions_window,
    calibrate_prices_on_date,
    calibrate_sec_events_and_sf1,
    save_calibration_report,
)
from antenna.collectors.alpaca import AlpacaActionsClient
from antenna.collectors.massive import MassiveClient
from antenna.collectors.sec_edgar import SecEdgarClient
from antenna.config import (
    ConfigError,
    load_b2_credentials,
    load_config,
    load_provider_credentials,
)
from antenna.gold import ALL_GOLD_TABLES, AntennaGoldReader, pull_mirror
from antenna.incident import build_incident_report, upload_incident_best_effort
from antenna.pipeline import MANIFEST_KEY, reconcile_weekly, sync_daily, verify_environment
from antenna.storage import S3ObjectStore


def _collect_known_secrets(cfg: Any) -> list[str]:
    """Best-effort collect loaded credential strings so error logs/incidents never leak them."""
    secrets: list[str] = []
    if cfg is None:
        return secrets
    try:
        b2 = load_b2_credentials(cfg.b2_credentials_file)
        secrets.extend([b2.application_key_id, b2.application_key])
    except Exception:
        pass
    try:
        prov = load_provider_credentials(cfg.providers_credentials_file)
        secrets.extend([prov.massive_api_key, prov.alpaca_api_key_id, prov.alpaca_api_secret_key])
    except Exception:
        pass
    return secrets


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="antenna",
        description="Self-hosted Sharadar-compatible US market data extension pipeline.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", type=Path, default=None, help="Path to config.json")
    p.add_argument("--cache-dir", type=Path, default=None, help="Override ephemeral cache directory")

    sub = p.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify B2, Massive, Alpaca, SEC, and Nasdaq connectivity")
    p_ver.add_argument("--no-write-probe", action="store_true", help="Skip B2 put/delete write check")

    p_seed = sub.add_parser("seed-base", help="Convert sealed Sharadar ZIPs -> base/ Parquet and upload to B2")
    p_seed.add_argument("--raw-dir", type=Path, required=True, help="Path to raw-sealed Sharadar snapshot directory")
    p_seed.add_argument("--work-dir", type=Path, required=True, help="Local staging directory for converted base/ Parquet")
    p_seed.add_argument("--cutoff", default="2026-10-29", help="Inclusive base cutoff date (YYYY-MM-DD)")
    p_seed.add_argument("--convert-only", action="store_true", help="Convert locally without uploading to B2")
    p_seed.add_argument("--no-readback", action="store_true", help="Skip full stream read-back on multi-100MB base uploads")

    p_cal = sub.add_parser("calibrate", help="Run quantitative overlap calibration vs sealed Sharadar archive")
    p_cal.add_argument("--raw-dir", type=Path, required=True, help="Path to raw-sealed Sharadar snapshot directory")
    p_cal.add_argument("--out", type=Path, default=Path("calibration/report.json"), help="Output JSON report path")
    p_cal.add_argument("--price-date", default="2026-10-29")
    p_cal.add_argument("--actions-start", default="2026-10-01")
    p_cal.add_argument("--actions-end", default="2026-10-29")

    p_sync = sub.add_parser("sync", help="Run daily / catch-up incremental extension sync")
    p_sync.add_argument("--until-date", default=None, help="Target end date (YYYY-MM-DD)")
    p_sync.add_argument("--max-days", type=int, default=None, help="Maximum trading sessions to process in one invocation")
    p_sync.add_argument("--skip-sec", action="store_true", help="Skip SEC EDGAR sync (prices/actions only)")
    p_sync.add_argument("--force-refetch-bars", action="store_true", help="Re-fetch Massive bars even if Bronze parquet already exists")
    p_sync.add_argument("--dry-run", action="store_true", help="Exercise pipeline read-only without writing any objects to B2")
    p_sync.add_argument(
        "--replay-days",
        type=int,
        default=0,
        help="With --dry-run, replay the latest N completed trading sessions when already up to date",
    )

    p_rec = sub.add_parser("reconcile", help="Run weekly corporate-action & manifest integrity reconciliation")
    p_rec.add_argument("--lookback-days", type=int, default=14)

    sub.add_parser("status", help="Display current remote manifest status from B2")

    p_pull = sub.add_parser("pull", help="Sync base/ + silver/ Parquet mirror locally from B2 for Gold queries")
    p_pull.add_argument("--dest", type=Path, required=True, help="Local mirror directory")
    p_pull.add_argument("--no-base", action="store_true", help="Only pull silver/ extension files")
    p_pull.add_argument("--base-years-from", type=int, default=None, help="Only pull base/ years >= N")

    p_exp = sub.add_parser("export", help="Export seamless Gold Sharadar-format tables from local mirror")
    p_exp.add_argument("--mirror", type=Path, required=True, help="Local mirror directory populated by `antenna pull`")
    p_exp.add_argument("--out", type=Path, required=True, help="Export output directory")
    p_exp.add_argument("--format", choices=("parquet", "csv-zip"), default="parquet")
    p_exp.add_argument("--start-date", default=None, help="Optional filter: export dated rows >= YYYY-MM-DD")
    p_exp.add_argument("--tables", nargs="*", default=list(ALL_GOLD_TABLES))

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = None
    try:
        cfg = load_config(args.config, cache_dir_override=args.cache_dir)

        if args.command == "verify":
            res = verify_environment(cfg, check_b2_write=not args.no_write_probe)
            print(json.dumps(res, indent=2))
            return 0 if res.get("all_ok") else 1

        if args.command == "seed-base":
            manifest = convert_sharadar_snapshot(
                args.raw_dir,
                args.work_dir,
                cutoff_date=args.cutoff,
                progress_cb=_log,
            )
            if args.convert_only:
                print(json.dumps({"converted": True, "total_bytes": manifest["total_bytes"]}, indent=2))
                return 0
            store = S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
            res = upload_base_snapshot(
                args.work_dir,
                manifest,
                store,
                snapshot_id=cfg.base_snapshot_id,
                verify_readback=not args.no_readback,
                progress_cb=_log,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "calibrate":
            prov = load_provider_credentials(cfg.providers_credentials_file)
            with (
                MassiveClient(prov.massive_api_key, rate_per_min=cfg.massive_rate_per_min) as massive,
                AlpacaActionsClient(prov.alpaca_api_key_id, prov.alpaca_api_secret_key) as alpaca,
                SecEdgarClient(
                    cfg.sec_user_agent,
                    cache_dir=cfg.cache_dir / "sec_calibration",
                    rate_per_sec=cfg.sec_rate_per_sec,
                ) as sec,
            ):
                _log("1/3 Calibrating Massive grouped daily bars vs Sharadar SEP/SFP...")
                px_rep = calibrate_prices_on_date(args.raw_dir, massive, test_date=args.price_date)
                _log("2/3 Calibrating Massive + Alpaca splits/dividends vs Sharadar ACTIONS...")
                act_rep = calibrate_actions_window(
                    args.raw_dir, massive, alpaca, start_date=args.actions_start, end_date=args.actions_end
                )
                _log("3/3 Calibrating SEC EDGAR EVENTS & Option A SF1 vs Sharadar (30-stock panel)...")
                sec_rep = calibrate_sec_events_and_sf1(args.raw_dir, sec)
            full_report = {"prices": px_rep, "actions": act_rep, "sec": sec_rep}
            save_calibration_report(full_report, args.out)
            print(json.dumps(full_report, indent=2))
            return 0

        if args.command == "sync":
            res = sync_daily(
                cfg,
                until_date=args.until_date,
                max_days=args.max_days,
                skip_sec=args.skip_sec,
                force_refetch_bars=args.force_refetch_bars,
                dry_run=args.dry_run,
                replay_days=args.replay_days,
                progress_cb=_log,
            )
            print(json.dumps(res))
            return 0

        if args.command == "reconcile":
            res = reconcile_weekly(cfg, lookback_days=args.lookback_days)
            print(json.dumps(res))
            return 0

        if args.command == "status":
            store = S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
            if not store.exists(MANIFEST_KEY):
                print(json.dumps({"status": "uninitialized", "base_manifest_exists": store.exists(f"base/{cfg.base_snapshot_id}/base_manifest.json")}))
                return 0
            print(json.dumps(store.get_json(MANIFEST_KEY), indent=2))
            return 0

        if args.command == "pull":
            store = S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
            res = pull_mirror(
                store,
                args.dest,
                snapshot_id=cfg.base_snapshot_id,
                include_base=not args.no_base,
                base_years_from=args.base_years_from,
                progress_cb=_log,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "export":
            with AntennaGoldReader(
                args.mirror,
                snapshot_id=cfg.base_snapshot_id,
                base_cutoff_date=cfg.base_cutoff_date,
            ) as gold:
                res = gold.export_tables(
                    args.out,
                    fmt=args.format,
                    tables=tuple(args.tables),
                    start_date=args.start_date,
                )
            print(json.dumps(res, indent=2))
            return 0

    except ConfigError as exc:
        print(json.dumps({"status": "config_error", "error": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:
        secrets = _collect_known_secrets(cfg)
        report = build_incident_report(
            command=str(getattr(args, "command", "unknown")),
            exc=exc,
            version=__version__,
            extra_secrets=secrets,
        )
        incident_key = None
        if (
            cfg is not None
            and args.command in ("sync", "reconcile")
            and not getattr(args, "dry_run", False)
        ):
            incident_key = upload_incident_best_effort(cfg, report)
        err_payload: dict[str, Any] = {
            "event": "antenna_error",
            "status": "error",
            "command": args.command,
            "error_type": report["error_type"],
            "error": report["error"],
            "fingerprint": report["fingerprint"],
            "incident_id": report["incident_id"],
        }
        if incident_key:
            err_payload["incident_key"] = incident_key
        print(json.dumps(err_payload), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
