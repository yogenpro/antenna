"""Secret-redacted incident reporting and zero-write dry-run storage adapter for Antenna."""

from __future__ import annotations

import hashlib
import json
import re
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from antenna.config import AppConfig, load_b2_credentials, redact_text
from antenna.storage import (
    ObjectStore,
    S3ObjectStore,
    StoredObjectInfo,
    atomic_write_bytes,
    sha256_bytes,
    utc_iso,
)

MAX_INCIDENT_JSON_BYTES = 16 * 1024

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]+=*", re.I), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    (re.compile(r"([a-z][a-z0-9+.-]*://)([^:@\s/]+):([^@\s/]+)@", re.I), r"\1[REDACTED]@"),
    (
        re.compile(
            r"((?:[?&]|\b)(?:api[_-]?key|token|secret|password|auth|access_token)\s*[=:]\s*)[^\s&\"']+",
            re.I,
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED]"),
)


def scrub_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    max_chars: int = 8000,
) -> str:
    """Redact literal secrets and common credential patterns and bound output size."""
    out = redact_text(str(text), [s for s in extra_secrets if s])
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    out = out.replace("\r\n", "\n").strip()
    if len(out) > max_chars:
        out = out[: max(0, max_chars - 16)] + "...[truncated]"
    return out


def build_incident_report(
    *,
    command: str,
    exc: BaseException,
    version: str,
    extra_secrets: Sequence[str] = (),
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a bounded, secret-free JSON incident document suitable for B2 upload or triage."""
    ts = datetime.now(UTC) if now is None else now.astimezone(UTC)
    error_type = type(exc).__name__
    error_msg = scrub_text(str(exc), extra_secrets=extra_secrets, max_chars=1500)
    raw_tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    tb_redacted = scrub_text(raw_tb, extra_secrets=extra_secrets, max_chars=8000)

    # Compute stable fingerprint from command, exception type, and deepest application frame.
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    top_frame = f"{Path(frames[-1].filename).name}:{frames[-1].name}" if frames else "no-frame"
    fp_seed = f"antenna\n{command}\n{error_type}\n{top_frame}"
    fingerprint = hashlib.sha256(fp_seed.encode("utf-8")).hexdigest()[:32]
    incident_id = f"antenna-{fingerprint[:12]}-{int(ts.timestamp())}"

    report: dict[str, Any] = {
        "schema_version": 1,
        "service": "antenna",
        "version": version,
        "command": command,
        "incident_id": incident_id,
        "fingerprint": fingerprint,
        "occurred_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error_type": error_type,
        "error": error_msg,
        "top_frame": top_frame,
        "traceback_redacted": tb_redacted,
    }

    encoded = json.dumps(report, sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_INCIDENT_JSON_BYTES:
        report["traceback_redacted"] = report["traceback_redacted"][:2048] + "...[truncated]"
    return report


def upload_incident_best_effort(
    cfg: AppConfig,
    report: dict[str, Any],
    *,
    store: ObjectStore | None = None,
) -> str | None:
    """Upload a redacted incident JSON to B2 under `incidents/YYYY/MM/DD/`; never raises."""
    try:
        target_store = store or S3ObjectStore(cfg, load_b2_credentials(cfg.b2_credentials_file))
        date_prefix = str(report.get("occurred_at") or utc_iso())[:10].replace("-", "/")
        incident_id = str(report.get("incident_id") or "incident")
        rel_key = f"incidents/{date_prefix}/{incident_id}.json"
        target_store.put_json(rel_key, report, verify_readback=False)
        return rel_key
    except Exception:
        return None


class ReadOnlyDryRunStore:
    """ObjectStore wrapper that serves reads from the underlying store and captures all writes in memory.

    Guarantees `--dry-run` can execute the real sync/transform pipeline end-to-end while
    making zero remote writes or deletes against B2.
    """

    def __init__(self, inner: ObjectStore) -> None:
        self._inner = inner
        self._staged: dict[str, bytes] = {}
        self._deleted: set[str] = set()
        self.recorded_writes: list[dict[str, Any]] = []

    def _norm(self, rel_key: str) -> str:
        return rel_key.lstrip("/")

    def exists(self, rel_key: str) -> bool:
        k = self._norm(rel_key)
        if k in self._deleted:
            return False
        if k in self._staged:
            return True
        return self._inner.exists(k)

    def list_keys(self, rel_prefix: str = "") -> list[str]:
        p = rel_prefix.lstrip("/")
        base = {k for k in self._inner.list_keys(p) if k not in self._deleted}
        staged = {k for k in self._staged if k.startswith(p)}
        return sorted(base | staged)

    def get_bytes(self, rel_key: str) -> bytes:
        k = self._norm(rel_key)
        if k in self._staged:
            return self._staged[k]
        if k in self._deleted:
            raise FileNotFoundError(f"Dry-run deleted key: {k}")
        return self._inner.get_bytes(k)

    def get_json(self, rel_key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(rel_key).decode("utf-8"))

    def download_file(
        self,
        rel_key: str,
        dest: Path,
        expected_sha256: str | None = None,
    ) -> Path:
        k = self._norm(rel_key)
        if k in self._staged:
            data = self._staged[k]
            if expected_sha256 and sha256_bytes(data) != expected_sha256:
                raise ValueError(f"Dry-run SHA-256 mismatch for {k}")
            atomic_write_bytes(dest, data)
            return dest
        return self._inner.download_file(k, dest, expected_sha256=expected_sha256)

    def put_bytes(
        self,
        rel_key: str,
        data: bytes,
        *,
        verify_readback: bool = True,
    ) -> StoredObjectInfo:
        del verify_readback
        k = self._norm(rel_key)
        digest = sha256_bytes(data)
        self._staged[k] = data
        self._deleted.discard(k)
        self.recorded_writes.append({"key": k, "bytes": len(data), "sha256": digest})
        return StoredObjectInfo(key=k, size=len(data), sha256=digest)

    def put_json(
        self,
        rel_key: str,
        payload: dict[str, Any],
        *,
        verify_readback: bool = True,
    ) -> StoredObjectInfo:
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.put_bytes(rel_key, encoded, verify_readback=verify_readback)

    def put_file(
        self,
        rel_key: str,
        src: Path,
        *,
        verify_readback: bool = True,
    ) -> StoredObjectInfo:
        return self.put_bytes(rel_key, src.read_bytes(), verify_readback=verify_readback)

    def delete(self, rel_key: str) -> None:
        k = self._norm(rel_key)
        self._staged.pop(k, None)
        self._deleted.add(k)
