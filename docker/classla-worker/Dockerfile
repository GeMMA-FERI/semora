FROM python:3.11.18-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS base
RUN apt-get update && \
    apt-get upgrade -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/*

FROM base AS builder

WORKDIR /build

# The archive URL names the immutable commit; Docker verifies its known SHA-256.
ADD --checksum=sha256:4b864aadf44a61e8f4c15120ec85581a896f04bed4a7fa31b3c14aca5978dcd5 \
    https://codeload.github.com/mitkonikov/classla/tar.gz/b2def18237f5bf27a4075aad70f89cdf5aac2a21 \
    /tmp/classla.tar.gz
RUN mkdir /build/classla && \
    tar -xzf /tmp/classla.tar.gz --strip-components=1 -C /build/classla && \
    rm /tmp/classla.tar.gz

COPY pyproject.toml README.md MANIFEST.in ./semora/
COPY src/ ./semora/src/

RUN python -m pip install --no-cache-dir \
      pip==26.3 hatchling==1.33.0 packaging==26.4 pathspec==1.1.1 pluggy==1.7.0 \
      setuptools==84.2.1 tomlkit==0.15.3 trove-classifiers==2026.9.21.13 wheel==0.48.0 && \
    python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels ./semora && \
    python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels ./classla

FROM base AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN test "$(uname -m)" = x86_64

COPY docker/classla-worker/requirements.lock /tmp/requirements.lock
RUN python -m pip install --no-cache-dir --require-hashes \
      --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /tmp/requirements.lock && \
    groupadd --system --gid 10001 worker && \
    useradd --system --uid 10001 --gid worker --home-dir /app --shell /usr/sbin/nologin worker && \
    mkdir -p /models && chmod 0555 /models
COPY --from=builder /wheels /wheels
COPY --from=builder /build/classla/LICENSE /usr/share/licenses/classla/LICENSE
RUN python -m pip install --no-cache-dir --no-deps /wheels/*.whl && \
    python -m pip check && rm -rf /wheels /tmp/requirements.lock

VOLUME ["/models"]
EXPOSE 8000
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=3s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2).read()"]
ENTRYPOINT ["python", "-m", "semora.execution.worker", "--host", "0.0.0.0", "--resources", "/models", "--token-file", "/run/secrets/worker-token"]
