FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CBN_PRESS_HOST=0.0.0.0 \
    CBN_PRESS_PORT=18482 \
    CBN_PRESS_DB=/app/data/cbn_press_ledger.db

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18482

CMD ["python3", "-m", "cbn_press_reduce.cli", "serve", "--host", "0.0.0.0", "--port", "18482"]
