from __future__ import annotations

import logging
from time import perf_counter
from typing import Any

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.relevance import predict_case


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relevant-priors")

app = FastAPI(title="Relevant Priors API", version="1.0.0")


class Study(BaseModel):
    study_id: str
    study_description: str = ""
    study_date: str | None = None


class Case(BaseModel):
    case_id: str
    patient_id: str | None = None
    patient_name: str | None = None
    current_study: Study
    prior_studies: list[Study] = Field(default_factory=list)


class PredictRequest(BaseModel):
    challenge_id: str | None = None
    schema_version: int | None = None
    generated_at: str | None = None
    cases: list[Case] = Field(default_factory=list)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(payload: PredictRequest, request: Request) -> dict[str, list[dict[str, Any]]]:
    started = perf_counter()
    raw_cases = [case.model_dump() for case in payload.cases]
    prior_count = sum(len(case.get("prior_studies") or []) for case in raw_cases)
    request_id = request.headers.get("x-request-id") or request.headers.get("x-correlation-id") or "-"

    predictions = []
    for case in raw_cases:
        predictions.extend(predict_case(case))

    logger.info(
        "request_id=%s cases=%d priors=%d predictions=%d elapsed_ms=%.1f",
        request_id,
        len(raw_cases),
        prior_count,
        len(predictions),
        (perf_counter() - started) * 1000,
    )
    return {"predictions": predictions}
