#!/usr/bin/env python3
"""Create a GitHub Release for a verified, published, Cosign-signed tag image.

Stdlib only. Runs in a dedicated downstream job with contents:write only after
tests, GHCR publication, and Cosign signing succeed.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

EXPECTED_REPO = "yogenpro/antenna"
API = "https://api.github.com"
TAG_RE = re.compile(r"v\d+\.\d+\.\d+\Z")
VERSION_RE = re.compile(r"v?(\d+(?:\.\d+){1,3})\Z")
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
RUN_ID_RE = re.compile(r"[1-9]\d*\Z")
MAX_RESPONSE = 4_000_000


class ReleaseError(Exception):
    """Fail-closed release verification or API error."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward GITHUB_TOKEN across redirects.
        return None


_OPENER = build_opener(_NoRedirect)


def http_request(method: str, url: str, headers: dict[str, str], data: bytes | None = None):
    request = Request(url, data=data, headers=headers, method=method)
    try:
        response = _OPENER.open(request, timeout=25)
    except HTTPError as exc:
        response = exc
    with response:
        body = response.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise ReleaseError("GitHub API response exceeded size limit")
        return response.status, body


def github_api(
    method: str,
    path: str,
    token: str,
    payload: dict | None = None,
    transport=http_request,
):
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": f"{EXPECTED_REPO}-release/1",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    status, body = transport(method, API + path, headers, data)
    parsed = None
    if body:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ReleaseError(f"invalid JSON from {method} {path} (HTTP {status})") from exc
    return status, parsed


def parse_version(tag: str) -> tuple[int, int, int, int] | None:
    match = VERSION_RE.fullmatch(tag)
    if not match:
        return None
    parts = tuple(int(part) for part in match.group(1).split("."))
    return parts + (0,) * (4 - len(parts))


def verify_tag_points_to_sha(
    repo: str, tag: str, commit_sha: str, token: str, transport=http_request
) -> None:
    encoded_tag = quote(tag, safe="")
    status, ref_data = github_api(
        "GET", f"/repos/{repo}/git/ref/tags/{encoded_tag}", token, transport=transport
    )
    if status != 200 or not isinstance(ref_data, dict):
        raise ReleaseError(f"remote tag {tag} not found (HTTP {status})")
    obj = ref_data.get("object")
    if not isinstance(obj, dict):
        raise ReleaseError("malformed git tag ref object")
    obj_type = obj.get("type")
    obj_sha = obj.get("sha")
    if not isinstance(obj_sha, str) or not SHA_RE.fullmatch(obj_sha):
        raise ReleaseError("invalid git tag ref SHA")
    if obj_type == "commit":
        target_sha = obj_sha
    elif obj_type == "tag":
        t_status, tag_data = github_api(
            "GET", f"/repos/{repo}/git/tags/{obj_sha}", token, transport=transport
        )
        if t_status != 200 or not isinstance(tag_data, dict):
            raise ReleaseError(f"annotated tag object {obj_sha} unreadable (HTTP {t_status})")
        inner = tag_data.get("object")
        if not isinstance(inner, dict) or inner.get("type") != "commit":
            raise ReleaseError("annotated tag does not target a commit")
        target_sha = inner.get("sha")
    else:
        raise ReleaseError(f"unsupported git tag object type: {obj_type!r}")
    if target_sha != commit_sha:
        raise ReleaseError(f"remote tag {tag} points to {target_sha}, expected {commit_sha}")


def decide_make_latest(repo: str, tag: str, token: str, transport=http_request) -> str:
    status, latest = github_api(
        "GET", f"/repos/{repo}/releases/latest", token, transport=transport
    )
    if status == 404:
        return "true"
    if status != 200 or not isinstance(latest, dict):
        raise ReleaseError(f"could not inspect latest release (HTTP {status})")
    latest_tag = latest.get("tag_name")
    if not isinstance(latest_tag, str):
        raise ReleaseError("malformed latest release tag_name")
    current_ver = parse_version(latest_tag)
    new_ver = parse_version(tag)
    if new_ver is None:
        raise ReleaseError(f"invalid release tag version: {tag}")
    if current_ver is None or new_ver > current_ver:
        return "true"
    return "false"


def build_release_body(
    repo: str, tag: str, digest: str, run_id: str, generated_body: str
) -> str:
    lines = [
        "Published and Cosign-signed `linux/amd64` container image:",
        "",
        "```",
        f"ghcr.io/{repo}:{tag}@{digest}",
        "```",
        "",
        f"Workflow run: https://github.com/{repo}/actions/runs/{run_id}",
    ]
    extra = generated_body.strip()
    if extra:
        lines.extend(["", extra])
    return "\n".join(lines) + "\n"


def ensure_release(env: dict[str, str], transport=http_request) -> dict[str, str]:
    repo = env.get("GITHUB_REPOSITORY", "")
    event = env.get("GITHUB_EVENT_NAME", "")
    ref = env.get("GITHUB_REF", "")
    sha = env.get("GITHUB_SHA", "")
    digest = env.get("IMAGE_DIGEST", "")
    run_id = env.get("GITHUB_RUN_ID", "")
    token = env.get("GITHUB_TOKEN", "")

    if repo != EXPECTED_REPO:
        raise ReleaseError(f"unexpected repository: {repo!r}")
    if event != "push":
        raise ReleaseError(f"release creation requires push event, got {event!r}")
    if not ref.startswith("refs/tags/"):
        raise ReleaseError(f"release creation requires a tag ref, got {ref!r}")
    tag = ref.removeprefix("refs/tags/")
    if not TAG_RE.fullmatch(tag):
        raise ReleaseError(f"release tag must match vX.Y.Z, got {tag!r}")
    if not SHA_RE.fullmatch(sha):
        raise ReleaseError("invalid GITHUB_SHA")
    if not DIGEST_RE.fullmatch(digest):
        raise ReleaseError(f"invalid published image digest: {digest!r}")
    if not RUN_ID_RE.fullmatch(run_id):
        raise ReleaseError(f"invalid GITHUB_RUN_ID: {run_id!r}")
    if not token:
        raise ReleaseError("GITHUB_TOKEN is required")

    verify_tag_points_to_sha(repo, tag, sha, token, transport=transport)

    encoded_tag = quote(tag, safe="")
    status, existing = github_api(
        "GET", f"/repos/{repo}/releases/tags/{encoded_tag}", token, transport=transport
    )
    if status == 200 and isinstance(existing, dict) and isinstance(existing.get("html_url"), str):
        return {"status": "exists", "tag": tag, "url": existing["html_url"]}
    if status != 404:
        raise ReleaseError(f"could not check existing release for {tag} (HTTP {status})")

    make_latest = decide_make_latest(repo, tag, token, transport=transport)

    notes_status, notes_data = github_api(
        "POST",
        f"/repos/{repo}/releases/generate-notes",
        token,
        payload={"tag_name": tag},
        transport=transport,
    )
    if notes_status != 200 or not isinstance(notes_data, dict):
        raise ReleaseError(f"could not generate release notes for {tag} (HTTP {notes_status})")
    generated_body = notes_data.get("body", "")
    if not isinstance(generated_body, str):
        raise ReleaseError("malformed generated release notes body")

    body = build_release_body(repo, tag, digest, run_id, generated_body)
    create_status, created = github_api(
        "POST",
        f"/repos/{repo}/releases",
        token,
        payload={
            "tag_name": tag,
            "name": tag,
            "body": body,
            "draft": False,
            "prerelease": False,
            "make_latest": make_latest,
        },
        transport=transport,
    )
    if create_status == 201 and isinstance(created, dict) and isinstance(created.get("html_url"), str):
        return {
            "status": "created",
            "tag": tag,
            "url": created["html_url"],
            "make_latest": make_latest,
        }
    if create_status == 422:
        recheck_status, recheck = github_api(
            "GET", f"/repos/{repo}/releases/tags/{encoded_tag}", token, transport=transport
        )
        if recheck_status == 200 and isinstance(recheck, dict) and isinstance(recheck.get("html_url"), str):
            return {"status": "exists", "tag": tag, "url": recheck["html_url"]}
    raise ReleaseError(f"could not create GitHub Release for {tag} (HTTP {create_status})")


def main() -> int:
    try:
        result = ensure_release(dict(os.environ))
    except (ReleaseError, OSError) as exc:
        print(f"release creation failed: {exc}", file=sys.stderr)
        return 1
    action = "Already exists" if result["status"] == "exists" else "Created"
    print(f"{action}: {result['url']}")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(f"### GitHub Release\n\n{action}: {result['url']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
