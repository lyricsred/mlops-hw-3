FROM python:3.12.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.toml .
COPY agent/embeddings.py agent/
RUN python -m agent.embeddings

COPY agent/ agent/
COPY nimbusdesk/ nimbusdesk/
COPY data/ data/
COPY db/ db/
COPY tools/ tools/
COPY tests/ tests/

