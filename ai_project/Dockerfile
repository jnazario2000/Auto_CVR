# Multi-stage copy of Docker CLI so the harness container can launch
# isolated sibling sandbox containers via the host Docker daemon.
FROM docker:27-cli AS docker-cli

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /workspace

COPY requirements-harness.txt /tmp/requirements-harness.txt
RUN pip install --no-cache-dir -r /tmp/requirements-harness.txt

COPY . /workspace

ENTRYPOINT ["python", "-m", "harness.cli"]
CMD ["--help"]
