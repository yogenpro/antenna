# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOME="/tmp"

RUN groupadd --gid 65532 antenna \
    && useradd --uid 65532 --gid 65532 --home-dir /tmp --shell /usr/sbin/nologin antenna \
    && mkdir -p /data /run/config /run/secrets \
    && chown -R 65532:65532 /data

WORKDIR /app
COPY --from=builder --chown=65532:65532 /app/.venv /app/.venv

USER 65532:65532

ENTRYPOINT ["antenna"]
CMD ["--help"]
