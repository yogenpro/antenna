"""Tests for config secret hygiene, S3/local object store, and bounded ephemeral cache."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from antenna.config import (
    ConfigError,
    load_b2_credentials,
    load_config,
    load_provider_credentials,
    redact_text,
)
from antenna.storage import EphemeralCache, LocalFileObjectStore, StorageError


def test_secret_file_rejects_world_readable_and_placeholders(tmp_path: Path) -> None:
    sec = tmp_path / "b2.json"
    sec.write_text(json.dumps({"application_key_id": "abc123456", "application_key": "xyz987654"}))
    os.chmod(sec, 0o644)
    with pytest.raises(ConfigError, match="world permissions"):
        load_b2_credentials(sec)

    os.chmod(sec, 0o600)
    creds = load_b2_credentials(sec)
    assert creds.application_key_id == "abc123456"
    assert "abc123456" not in repr(creds)
    assert "xyz987654" not in repr(creds)

    # Reject placeholder
    sec.write_text(json.dumps({"application_key_id": "PASTE_B2_KEY_ID", "application_key": "xyz987654"}))
    with pytest.raises(ConfigError, match="Placeholder"):
        load_b2_credentials(sec)

    # Reject symlink
    real_p = tmp_path / "real_prov.json"
    real_p.write_text(
        json.dumps(
            {
                "massive_api_key": "mass123456",
                "alpaca_api_key_id": "PK1234567890",
                "alpaca_api_secret_key": "sec123456789",
            }
        )
    )
    os.chmod(real_p, 0o600)
    link_p = tmp_path / "link_prov.json"
    link_p.symlink_to(real_p)
    with pytest.raises(ConfigError, match="non-symlink"):
        load_provider_credentials(link_p)

    prov = load_provider_credentials(real_p)
    assert prov.alpaca_is_paper is True
    assert "mass123456" not in repr(prov)
    assert redact_text("err mass123456 here", [prov.massive_api_key]) == "err [REDACTED] here"


def test_load_config_validates_https_and_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "s3_endpoint": "https://s3.us-west-004.backblazeb2.com/",
                "s3_region": "us-west-004",
                "s3_bucket": "test-bucket",
                "s3_prefix": "sharadar",
                "sec_user_agent": "AntennaTest/1.0 (test@example.com)",
                "b2_credentials_file": str(tmp_path / "b2.json"),
                "providers_credentials_file": str(tmp_path / "providers.json"),
            }
        )
    )
    cfg = load_config(cfg_file, cache_dir_override=tmp_path / "cache")
    assert cfg.s3_endpoint == "https://s3.us-west-004.backblazeb2.com"
    assert cfg.normalized_prefix() == "sharadar/"
    assert cfg.cache_dir == tmp_path / "cache"


def test_ephemeral_cache_lru_eviction_and_rehydration(tmp_path: Path) -> None:
    store = LocalFileObjectStore(tmp_path / "remote")
    cache = EphemeralCache(tmp_path / "cache", max_bytes=200, min_free_bytes=1024)

    i1 = store.put_bytes("bronze/a.bin", b"A" * 120)
    i2 = store.put_bytes("bronze/b.bin", b"B" * 120)
    i3 = store.put_bytes("silver/keep.bin", b"K" * 60)

    p1 = cache.ensure_cached(store, "bronze/a.bin", expected_sha256=i1.sha256)
    p3 = cache.ensure_cached(store, "silver/keep.bin", expected_sha256=i3.sha256)
    assert p1.is_file() and p3.is_file()

    # Caching b.bin pushes total to 300 > 200 -> evicts oldest unprotected bronze/a.bin, keeps silver/keep.bin
    p2 = cache.ensure_cached(store, "bronze/b.bin", expected_sha256=i2.sha256)
    assert p2.is_file()
    assert p3.is_file()
    assert not p1.exists()

    # SHA-256 mismatch detection
    with pytest.raises(StorageError, match="SHA-256 mismatch"):
        store.download_file("bronze/b.bin", tmp_path / "bad.bin", expected_sha256="0" * 64)
