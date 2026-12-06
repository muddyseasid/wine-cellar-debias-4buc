FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CELLAR_APP_HOST=0.0.0.0 \
    CELLAR_APP_PORT=8000 \
    CELLAR_DB_PATH=/var/lib/wine_cellar/cellar_state.db \
    CELLAR_POLICY_PATH=/app/configs/cellar_recall_policy.json

WORKDIR /app

RUN mkdir -p /var/lib/wine_cellar

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY docs ./docs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read()"

CMD ["python3", "-m", "wine_cellar_recall.server", "--host", "0.0.0.0", "--port", "8000"]
