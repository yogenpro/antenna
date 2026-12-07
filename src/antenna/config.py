"""Configuration and strict secret-file loading for Antenna.

Secrets are always loaded from dedicated read-only files outside Git trees
(e.g. ~/.config/antenna/{b2,providers}.json locally, /etc/antenna/*.json on VPS)
and never logged or serialized into manifests.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    """Raised when configuration or secret files are missing, unsafe, or invalid."""


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "antenna" / "config.json"

_PLACEHOLDER_MARKERS = (
    "PASTE_",
    "YOUR_",
    "CHANGEME",
    "REPLACE_ME",
    "DEDICATED_KEY",
)


def _check_secret_file(path: Path, *, allow_group_read: bool = True) -> None:
    if not path.exists():
        raise ConfigError(f"Secret file not found: {path}")
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ConfigError(f"Secret file must be a regular non-symlink file: {path}")
    mode = stat.S_IMODE(st.st_mode)
    # Disallow any world permissions (o+rwx) and any group write/exec.
    if mode & 0o007:
        raise ConfigError(
            f"Secret file {path} has world permissions ({oct(mode)}); restrict to 0600 or 0440."
        )
    if not allow_group_read and (mode & 0o070):
        raise ConfigError(
            f"Secret file {path} has group permissions ({oct(mode)}); restrict to 0600 or 0400."
        )
    if mode & 0o030:
        raise ConfigError(
            f"Secret file {path} must not be group-writable/executable ({oct(mode)})."
        )


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"Failed to parse JSON config {path}: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"Expected JSON object in {path}")
    return data


def _require_str(data: dict[str, Any], key: str, label: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"Missing or empty {label}.{key}")
    s = val.strip()
    upper = s.upper()
    if any(marker in upper for marker in _PLACEHOLDER_MARKERS):
        raise ConfigError(f"Placeholder value detected in {label}.{key}")
    return s


@dataclass(frozen=True)
class B2Credentials:
    application_key_id: str
    application_key: str

    def __repr__(self) -> str:
        return "B2Credentials(application_key_id='***', application_key='***')"


@dataclass(frozen=True)
class ProviderCredentials:
    massive_api_key: str
    alpaca_api_key_id: str
    alpaca_api_secret_key: str

    @property
    def alpaca_is_paper(self) -> bool:
        return self.alpaca_api_key_id.startswith("PK")

    def __repr__(self) -> str:
        return (
            "ProviderCredentials(massive_api_key='***', "
            f"alpaca_is_paper={self.alpaca_is_paper})"
        )


@dataclass(frozen=True)
class AppConfig:
    s3_endpoint: str
    s3_region: str
    s3_bucket: str
    s3_prefix: str
    sec_user_agent: str
    b2_credentials_file: Path
    providers_credentials_file: Path | None
    cache_dir: Path
    cache_max_bytes: int = 2 * 1024**3
    min_free_bytes: int = 2 * 1024**3
    base_snapshot_id: str = "sharadar-20261029"
    base_cutoff_date: str = "2026-10-29"
    massive_rate_per_min: float = 4.5
    sec_rate_per_sec: float = 7.0
    http_timeout_sec: float = 30.0

    def normalized_prefix(self) -> str:
        p = self.s3_prefix.strip().lstrip("/")
        if p and not p.endswith("/"):
            p += "/"
        return p


def load_config(
    config_path: Path | str | None = None,
    *,
    cache_dir_override: Path | str | None = None,
) -> AppConfig:
    path = Path(
        config_path
        or os.environ.get("ANTENNA_CONFIG")
        or DEFAULT_CONFIG_PATH
    ).expanduser()
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    raw = _load_json_dict(path)

    s3_endpoint = _require_str(raw, "s3_endpoint", "config").rstrip("/")
    if not s3_endpoint.startswith("https://"):
        raise ConfigError("config.s3_endpoint must use https://")
    s3_region = _require_str(raw, "s3_region", "config")
    s3_bucket = _require_str(raw, "s3_bucket", "config")
    s3_prefix = str(raw.get("s3_prefix", "") or "").strip()
    sec_user_agent = _require_str(raw, "sec_user_agent", "config")

    b2_path = Path(_require_str(raw, "b2_credentials_file", "config")).expanduser()
    prov_raw = raw.get("providers_credentials_file")
    prov_path = Path(str(prov_raw)).expanduser() if prov_raw else None

    if cache_dir_override is not None:
        cache_dir = Path(cache_dir_override).expanduser()
    elif os.environ.get("ANTENNA_CACHE_DIR"):
        cache_dir = Path(os.environ["ANTENNA_CACHE_DIR"]).expanduser()
    elif raw.get("cache_dir"):
        cache_dir = Path(str(raw["cache_dir"])).expanduser()
    else:
        cache_dir = Path.home() / ".cache" / "antenna"

    return AppConfig(
        s3_endpoint=s3_endpoint,
        s3_region=s3_region,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        sec_user_agent=sec_user_agent,
        b2_credentials_file=b2_path,
        providers_credentials_file=prov_path,
        cache_dir=cache_dir,
        cache_max_bytes=int(raw.get("cache_max_bytes", 2 * 1024**3)),
        min_free_bytes=int(raw.get("min_free_bytes", 2 * 1024**3)),
        base_snapshot_id=str(raw.get("base_snapshot_id", "sharadar-20261029")),
        base_cutoff_date=str(raw.get("base_cutoff_date", "2026-10-29")),
        massive_rate_per_min=float(raw.get("massive_rate_per_min", 4.5)),
        sec_rate_per_sec=float(raw.get("sec_rate_per_sec", 7.0)),
        http_timeout_sec=float(raw.get("http_timeout_sec", 30.0)),
    )


def load_b2_credentials(path: Path) -> B2Credentials:
    _check_secret_file(path, allow_group_read=True)
    raw = _load_json_dict(path)
    return B2Credentials(
        application_key_id=_require_str(raw, "application_key_id", "b2"),
        application_key=_require_str(raw, "application_key", "b2"),
    )


def load_provider_credentials(path: Path | None) -> ProviderCredentials:
    if path is None:
        raise ConfigError("providers_credentials_file is not configured.")
    _check_secret_file(path, allow_group_read=True)
    raw = _load_json_dict(path)
    return ProviderCredentials(
        massive_api_key=_require_str(raw, "massive_api_key", "providers"),
        alpaca_api_key_id=_require_str(raw, "alpaca_api_key_id", "providers"),
        alpaca_api_secret_key=_require_str(raw, "alpaca_api_secret_key", "providers"),
    )


def redact_text(text: str, secrets: list[str]) -> str:
    """Scrub any accidental secret occurrence from diagnostic strings."""
    out = text
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    return out
