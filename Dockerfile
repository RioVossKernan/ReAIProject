# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # CPU-only PyTorch wheels (~200MB instead of several GB of CUDA libs)
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

# git is needed because requirements.txt installs Crafter straight from GitHub
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the requirement files first so the dependency layer stays cached
# until one of them changes. Both files are resolved in a single pip call so
# version constraints (e.g. crafter) are reconciled together.
COPY requirements.txt ./requirements.txt
COPY World_Model/requirements.txt ./World_Model/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt -r World_Model/requirements.txt

# Run as an unprivileged user (UID 1000 matches the default user on most Linux
# hosts, so files written to the bind-mounted /app stay owned by you).
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser . .
USER appuser

CMD ["python", "run_random.py"]
