FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    SP_CRIME_BASE_DIR=/app

WORKDIR /app

# Create non-root runtime user
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml README.md LICENSE ./
COPY modules/ ./modules/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /app/data/raw /app/data/interim /app/data/processed /app/models/checkpoints /app/models/final \
    && chown -R appuser:appgroup /app

USER appuser

ENTRYPOINT ["sp-crime-risk"]
CMD ["train", "--synthetic", "--iterations", "5"]
