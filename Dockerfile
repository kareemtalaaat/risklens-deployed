# RiskLens decision service: non-root, pinned, reachable from outside the container.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY config.toml ./
COPY reports ./reports
COPY models ./models

FROM base AS test

RUN pip install --no-cache-dir pytest==8.4.2 httpx==0.29.0

COPY tests ./tests
COPY monitoring ./monitoring
COPY pytest.ini ./

CMD ["pytest", "-v"]

FROM base AS runtime

COPY streamlit_app.py ./

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
