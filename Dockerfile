FROM python:3.15-slim

# Copy uv binary from official image for fast, reproducible installs
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /uvx /bin/

WORKDIR /app

# Install dependencies first to leverage Docker layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --frozen

# Copy application source
COPY shared ./shared
COPY migrations ./migrations
COPY gateway ./gateway
COPY control ./control
COPY worker ./worker
COPY agent ./agent
COPY scripts ./scripts

# Run without root rights, so a break-in could do less damage.
RUN useradd --create-home --uid 10001 app
USER app

ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

# One image, multiple start commands (override CMD per Railway service).
# Default starts the public gateway listening on $PORT.
CMD ["sh", "-c", "uv run --no-sync uvicorn gateway.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
