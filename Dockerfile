FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY modules/ ./modules/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY data/ ./data/
COPY models/ ./models/

CMD ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]
