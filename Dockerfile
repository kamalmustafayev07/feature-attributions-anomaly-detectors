# Runs the project on the CPU. The dataset is not inside the image, it is mounted when the
# container starts (see README).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Packages first, so a change in our code does not install everything again.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
RUN uv sync --frozen

VOLUME ["/app/data", "/app/results"]

CMD ["uv", "run", "python", "scripts/run_all.py", "--level", "1"]
