FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir hipporag sentence-transformers

COPY adapter.py /app/adapter.py
COPY metrics_text.py /app/metrics_text.py

ENTRYPOINT ["python3", "/app/adapter.py"]
