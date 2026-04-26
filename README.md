# Relevant Priors API

FastAPI service for the `relevant-priors-v1` challenge. It accepts a batch of current/prior radiology studies and returns exactly one relevance prediction per prior study.

## Run with Docker

```bash
docker compose up --build
```

Endpoint:

```text
POST /predict
GET /health
```

Quick smoke test:

```bash
curl -s http://localhost:8000/health
```

## Test

```bash
docker compose run --rm api pytest
```

If you have the labeled public split:

```bash
docker compose run --rm -v "$PWD/public_eval.json:/app/public_eval.json:ro" api python scripts/evaluate_public.py public_eval.json
```

## Deploy

```bash
docker build -t relevant-priors-api .
docker run -p 8000:8000 relevant-priors-api
```
