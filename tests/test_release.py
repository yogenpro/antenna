from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40
TAG_OBJ_SHA = "b" * 40
DIGEST = "sha256:" + "c" * 64


def _load_create_release():
    spec = importlib.util.spec_from_file_location(
        "antenna_create_release", ROOT / ".github/scripts/create-release.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _split_workflow_jobs(text: str) -> tuple[str, dict[str, str]]:
    header, _, rest = text.partition("\njobs:\n")
    jobs: dict[str, list[str]] = {}
    current = None
    for line in rest.splitlines():
        match = re.match(r"^  ([a-z][a-z0-9_-]*):\s*$", line)
        if match:
            current = match.group(1)
            jobs[current] = []
        elif current is not None:
            jobs[current].append(line)
    return header, {name: "\n".join(lines) for name, lines in jobs.items()}


def _base_env(**overrides: str) -> dict[str, str]:
    env = {
        "GITHUB_REPOSITORY": "yogenpro/antenna",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/tags/v0.1.4",
        "GITHUB_SHA": SHA,
        "IMAGE_DIGEST": DIGEST,
        "GITHUB_RUN_ID": "987654",
        "GITHUB_TOKEN": "test-token",
    }
    env.update(overrides)
    return env


def _fake_transport(routes: dict[tuple[str, str], tuple[int, dict | None]]):
    calls: list[tuple[str, str, dict | None]] = []

    def transport(method: str, url: str, headers: dict[str, str], data: bytes | None = None):
        assert url.startswith("https://api.github.com/")
        assert headers.get("Authorization") == "Bearer test-token"
        path = url.removeprefix("https://api.github.com")
        payload = json.loads(data.decode("utf-8")) if data else None
        calls.append((method, path, payload))
        key = (method, path)
        assert key in routes, f"unexpected request: {key}"
        status, body = routes[key]
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        return status, raw

    return transport, calls


def test_publish_workflow_release_job_is_isolated_and_pinned():
    body = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    actions = re.findall(r"uses:\s*(\S+)", body)
    assert actions
    assert all(re.fullmatch(r"[\w-]+/[\w-]+@[a-f0-9]{40}", action) for action in actions)
    assert "pull_request_target" not in body

    header, jobs = _split_workflow_jobs(body)
    assert "permissions: {}" in header
    assert "contents: write" not in header
    assert set(jobs) == {"publish", "release"}

    publish_job = jobs["publish"]
    assert "contents: write" not in publish_job
    assert "digest: ${{ steps.build.outputs.digest }}" in publish_job
    assert "persist-credentials: false" in publish_job

    release_job = jobs["release"]
    assert "needs: publish" in release_job
    assert (
        "github.repository == 'yogenpro/antenna' && startsWith(github.ref, 'refs/tags/v') && github.event_name == 'push'"
        in release_job
    )
    assert "contents: write" in release_job
    assert "packages: write" not in release_job
    assert "id-token: write" not in release_job
    assert "persist-credentials: false" in release_job
    assert "python3 .github/scripts/create-release.py" in release_job


def test_creates_release_for_annotated_tag_and_marks_latest():
    mod = _load_create_release()
    transport, calls = _fake_transport(
        {
            ("GET", "/repos/yogenpro/antenna/git/ref/tags/v0.1.4"): (
                200,
                {"object": {"type": "tag", "sha": TAG_OBJ_SHA}},
            ),
            ("GET", f"/repos/yogenpro/antenna/git/tags/{TAG_OBJ_SHA}"): (
                200,
                {"object": {"type": "commit", "sha": SHA}},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/tags/v0.1.4"): (
                404,
                {"message": "Not Found"},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/latest"): (200, {"tag_name": "v0.1.3"}),
            ("POST", "/repos/yogenpro/antenna/releases/generate-notes"): (
                200,
                {"name": "v0.1.4", "body": "## What's Changed\n* Add test"},
            ),
            ("POST", "/repos/yogenpro/antenna/releases"): (
                201,
                {"html_url": "https://github.com/yogenpro/antenna/releases/tag/v0.1.4"},
            ),
        }
    )

    result = mod.ensure_release(_base_env(), transport=transport)
    assert result["status"] == "created"
    assert result["make_latest"] == "true"

    payload = calls[-1][2]
    assert payload is not None
    assert payload["tag_name"] == "v0.1.4"
    assert payload["draft"] is False
    assert payload["prerelease"] is False
    assert payload["make_latest"] == "true"
    assert f"ghcr.io/yogenpro/antenna:v0.1.4@{DIGEST}" in payload["body"]
    assert "https://github.com/yogenpro/antenna/actions/runs/987654" in payload["body"]
    assert "## What's Changed" in payload["body"]


def test_older_tag_never_demotes_newer_latest_release():
    mod = _load_create_release()
    transport, calls = _fake_transport(
        {
            ("GET", "/repos/yogenpro/antenna/git/ref/tags/v0.1.2"): (
                200,
                {"object": {"type": "commit", "sha": SHA}},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/tags/v0.1.2"): (
                404,
                {"message": "Not Found"},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/latest"): (200, {"tag_name": "v0.1.3"}),
            ("POST", "/repos/yogenpro/antenna/releases/generate-notes"): (
                200,
                {"name": "v0.1.2", "body": ""},
            ),
            ("POST", "/repos/yogenpro/antenna/releases"): (
                201,
                {"html_url": "https://github.com/yogenpro/antenna/releases/tag/v0.1.2"},
            ),
        }
    )

    result = mod.ensure_release(_base_env(GITHUB_REF="refs/tags/v0.1.2"), transport=transport)
    assert result["make_latest"] == "false"
    assert calls[-1][2] is not None
    assert calls[-1][2]["make_latest"] == "false"


def test_first_release_marks_latest_when_none_exist():
    mod = _load_create_release()
    transport, calls = _fake_transport(
        {
            ("GET", "/repos/yogenpro/antenna/git/ref/tags/v0.1.0"): (
                200,
                {"object": {"type": "commit", "sha": SHA}},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/tags/v0.1.0"): (
                404,
                {"message": "Not Found"},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/latest"): (404, {"message": "Not Found"}),
            ("POST", "/repos/yogenpro/antenna/releases/generate-notes"): (
                200,
                {"name": "v0.1.0", "body": ""},
            ),
            ("POST", "/repos/yogenpro/antenna/releases"): (
                201,
                {"html_url": "https://github.com/yogenpro/antenna/releases/tag/v0.1.0"},
            ),
        }
    )

    result = mod.ensure_release(_base_env(GITHUB_REF="refs/tags/v0.1.0"), transport=transport)
    assert result["make_latest"] == "true"
    assert calls[-1][2] is not None
    assert calls[-1][2]["make_latest"] == "true"


def test_existing_release_is_left_untouched():
    mod = _load_create_release()
    transport, calls = _fake_transport(
        {
            ("GET", "/repos/yogenpro/antenna/git/ref/tags/v0.1.4"): (
                200,
                {"object": {"type": "commit", "sha": SHA}},
            ),
            ("GET", "/repos/yogenpro/antenna/releases/tags/v0.1.4"): (
                200,
                {"html_url": "https://github.com/yogenpro/antenna/releases/tag/v0.1.4"},
            ),
        }
    )

    result = mod.ensure_release(_base_env(), transport=transport)
    assert result["status"] == "exists"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"GITHUB_REPOSITORY": "someone/fork"},
        {"GITHUB_EVENT_NAME": "workflow_dispatch"},
        {"GITHUB_REF": "refs/heads/main"},
        {"GITHUB_REF": "refs/tags/v0.1.4-rc1"},
        {"IMAGE_DIGEST": "sha256:short"},
        {"GITHUB_TOKEN": ""},
    ],
)
def test_rejects_untrusted_context(overrides: dict[str, str]):
    mod = _load_create_release()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("should not call API")

    with pytest.raises(mod.ReleaseError):
        mod.ensure_release(_base_env(**overrides), transport=forbidden)


def test_rejects_mismatched_tag_commit_sha():
    mod = _load_create_release()
    transport, _ = _fake_transport(
        {
            ("GET", "/repos/yogenpro/antenna/git/ref/tags/v0.1.4"): (
                200,
                {"object": {"type": "commit", "sha": "d" * 40}},
            ),
        }
    )
    with pytest.raises(mod.ReleaseError):
        mod.ensure_release(_base_env(), transport=transport)
