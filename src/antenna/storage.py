"""S3-compatible Backblaze B2 object storage adapter + bounded ephemeral local cache.

Design invariants:
- Object storage is the single durable source of truth; local disk is strictly ephemeral cache.
- Every uploaded object is verified via size + SHA-256 read-back (or multipart ETag + length check
  for very large objects, with explicit full read-back for manifests and silver tables).
- Local cache enforces both a maximum cache byte cap and a minimum host free-space floor.
- Manifests are published last via atomic overwrite after all referenced data objects verify cleanly.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from antenna.config import AppConfig, B2Credentials


class StorageError(RuntimeError):
    """Raised on object storage, verification, or local-space-floor errors."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(path, encoded)


@dataclass(frozen=True)
class StoredObjectInfo:
    key: str
    size: int
    sha256: str


class ObjectStore(Protocol):
    def exists(self, rel_key: str) -> bool: ...
    def list_keys(self, rel_prefix: str = "") -> list[str]: ...
    def get_bytes(self, rel_key: str) -> bytes: ...
    def get_json(self, rel_key: str) -> dict[str, Any]: ...
    def download_file(self, rel_key: str, dest: Path, expected_sha256: str | None = None) -> Path: ...
    def put_bytes(self, rel_key: str, data: bytes, *, verify_readback: bool = True) -> StoredObjectInfo: ...
    def put_json(self, rel_key: str, payload: dict[str, Any], *, verify_readback: bool = True) -> StoredObjectInfo: ...
    def put_file(self, rel_key: str, src: Path, *, verify_readback: bool = True) -> StoredObjectInfo: ...
    def delete(self, rel_key: str) -> None: ...


class S3ObjectStore:
    """S3v4 Backblaze B2-compatible object store with hash verification."""

    def __init__(self, cfg: AppConfig, creds: B2Credentials) -> None:
        self.bucket = cfg.s3_bucket
        self.prefix = cfg.normalized_prefix()
        self.client = boto3.client(
            "s3",
            endpoint_url=cfg.s3_endpoint,
            region_name=cfg.s3_region,
            aws_access_key_id=creds.application_key_id,
            aws_secret_access_key=creds.application_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 5, "mode": "standard"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def _full_key(self, rel_key: str) -> str:
        clean = rel_key.lstrip("/")
        return f"{self.prefix}{clean}"

    def _strip_prefix(self, full_key: str) -> str:
        if self.prefix and full_key.startswith(self.prefix):
            return full_key[len(self.prefix) :]
        return full_key

    def exists(self, rel_key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._full_key(rel_key))
            return True
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 404 or code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise StorageError(f"S3 head_object failed for {rel_key}: {code}") from None

    def list_keys(self, rel_prefix: str = "") -> list[str]:
        full_prefix = self._full_key(rel_prefix) if rel_prefix else self.prefix
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                keys.append(self._strip_prefix(obj["Key"]))
        return sorted(keys)

    def get_bytes(self, rel_key: str) -> bytes:
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=self._full_key(rel_key))
            return resp["Body"].read()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "Unknown")
            raise StorageError(f"S3 get_object failed for {rel_key}: {code}") from None

    def get_json(self, rel_key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(rel_key).decode("utf-8"))

    def download_file(
        self, rel_key: str, dest: Path, expected_sha256: str | None = None
    ) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".dl-", dir=dest.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            self.client.download_file(self.bucket, self._full_key(rel_key), str(tmp))
            if expected_sha256 is not None:
                actual = sha256_file(tmp)
                if actual != expected_sha256:
                    raise StorageError(
                        f"Downloaded SHA-256 mismatch for {rel_key}: "
                        f"expected {expected_sha256[:12]}, got {actual[:12]}"
                    )
            os.replace(tmp, dest)
            return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def put_bytes(
        self, rel_key: str, data: bytes, *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        digest = sha256_bytes(data)
        full_key = self._full_key(rel_key)
        self.client.put_object(
            Bucket=self.bucket,
            Key=full_key,
            Body=data,
            Metadata={"sha256": digest},
        )
        if verify_readback:
            back = self.get_bytes(rel_key)
            if len(back) != len(data) or sha256_bytes(back) != digest:
                raise StorageError(f"Read-back verification failed for {rel_key}")
        return StoredObjectInfo(key=rel_key.lstrip("/"), size=len(data), sha256=digest)

    def put_json(
        self, rel_key: str, payload: dict[str, Any], *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.put_bytes(rel_key, encoded, verify_readback=verify_readback)

    def put_file(
        self, rel_key: str, src: Path, *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        size = src.stat().st_size
        digest = sha256_file(src)
        full_key = self._full_key(rel_key)
        self.client.upload_file(
            str(src),
            self.bucket,
            full_key,
            ExtraArgs={"Metadata": {"sha256": digest}},
        )
        head = self.client.head_object(Bucket=self.bucket, Key=full_key)
        remote_len = int(head.get("ContentLength", -1))
        if remote_len != size:
            raise StorageError(
                f"Remote size mismatch for {rel_key}: expected {size}, got {remote_len}"
            )
        if verify_readback:
            h = hashlib.sha256()
            resp = self.client.get_object(Bucket=self.bucket, Key=full_key)
            body = resp["Body"]
            n = 0
            while True:
                chunk = body.read(1024 * 1024)
                if not chunk:
                    break
                n += len(chunk)
                h.update(chunk)
            if n != size or h.hexdigest() != digest:
                raise StorageError(f"Stream read-back hash mismatch for {rel_key}")
        return StoredObjectInfo(key=rel_key.lstrip("/"), size=size, sha256=digest)

    def delete(self, rel_key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._full_key(rel_key))


class LocalFileObjectStore:
    """Filesystem-backed ObjectStore for deterministic offline tests and local development."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, rel_key: str) -> Path:
        clean = rel_key.lstrip("/")
        p = (self.root / clean).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise StorageError(f"Unsafe key outside store root: {rel_key}")
        return p

    def exists(self, rel_key: str) -> bool:
        return self._path(rel_key).is_file()

    def list_keys(self, rel_prefix: str = "") -> list[str]:
        base = self.root.resolve()
        prefix = rel_prefix.lstrip("/")
        out: list[str] = []
        for p in base.rglob("*"):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                if not prefix or rel.startswith(prefix):
                    out.append(rel)
        return sorted(out)

    def get_bytes(self, rel_key: str) -> bytes:
        p = self._path(rel_key)
        if not p.is_file():
            raise StorageError(f"Missing key: {rel_key}")
        return p.read_bytes()

    def get_json(self, rel_key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(rel_key).decode("utf-8"))

    def download_file(
        self, rel_key: str, dest: Path, expected_sha256: str | None = None
    ) -> Path:
        data = self.get_bytes(rel_key)
        if expected_sha256 is not None and sha256_bytes(data) != expected_sha256:
            raise StorageError(f"SHA-256 mismatch for {rel_key}")
        atomic_write_bytes(dest, data)
        return dest

    def put_bytes(
        self, rel_key: str, data: bytes, *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        p = self._path(rel_key)
        atomic_write_bytes(p, data)
        digest = sha256_bytes(data)
        if verify_readback and sha256_file(p) != digest:
            raise StorageError(f"Read-back mismatch for {rel_key}")
        return StoredObjectInfo(key=rel_key.lstrip("/"), size=len(data), sha256=digest)

    def put_json(
        self, rel_key: str, payload: dict[str, Any], *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.put_bytes(rel_key, encoded, verify_readback=verify_readback)

    def put_file(
        self, rel_key: str, src: Path, *, verify_readback: bool = True
    ) -> StoredObjectInfo:
        p = self._path(rel_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, p)
        digest = sha256_file(src)
        if verify_readback and sha256_file(p) != digest:
            raise StorageError(f"Read-back mismatch for {rel_key}")
        return StoredObjectInfo(key=rel_key.lstrip("/"), size=p.stat().st_size, sha256=digest)

    def delete(self, rel_key: str) -> None:
        self._path(rel_key).unlink(missing_ok=True)


class EphemeralCache:
    """Bounded local cache directory with host free-space floor and LRU pruning."""

    def __init__(
        self,
        root: Path,
        *,
        max_bytes: int = 2 * 1024**3,
        min_free_bytes: int = 2 * 1024**3,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.min_free_bytes = min_free_bytes

    def path_for(self, rel_key: str) -> Path:
        clean = rel_key.lstrip("/")
        p = (self.root / clean).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise StorageError(f"Unsafe cache path: {rel_key}")
        return p

    def check_free_space(self) -> int:
        usage = shutil.disk_usage(self.root)
        if usage.free < self.min_free_bytes:
            raise StorageError(
                f"Host free disk space ({usage.free} B) is below safety floor "
                f"({self.min_free_bytes} B); halting before writing."
            )
        return usage.free

    def used_bytes(self) -> int:
        total = 0
        for p in self.root.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
        return total

    def enforce_budget(self, *, protect_prefixes: tuple[str, ...] = ("silver/", "manifest.json")) -> int:
        """Evict oldest unprotected cache files until total size <= max_bytes."""
        files: list[tuple[float, int, Path]] = []
        total = 0
        base = self.root.resolve()
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            st = p.stat()
            total += st.st_size
            rel = p.relative_to(base).as_posix()
            if not any(rel.startswith(pref) for pref in protect_prefixes):
                files.append((st.st_mtime, st.st_size, p))
        if total <= self.max_bytes:
            return 0
        files.sort(key=lambda item: item[0])
        removed = 0
        for _mtime, sz, p in files:
            if total <= self.max_bytes:
                break
            p.unlink(missing_ok=True)
            total -= sz
            removed += 1
        return removed

    def ensure_cached(
        self,
        store: ObjectStore,
        rel_key: str,
        *,
        expected_sha256: str | None = None,
    ) -> Path:
        dest = self.path_for(rel_key)
        if dest.is_file():
            if expected_sha256 is None or sha256_file(dest) == expected_sha256:
                os.utime(dest, None)
                return dest
        self.check_free_space()
        store.download_file(rel_key, dest, expected_sha256=expected_sha256)
        self.enforce_budget()
        return dest


def utc_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
