"""FastAPI service for the term deposit decision. uvicorn src.api:app --host 0.0.0.0 --port 8000 The model is loaded once at startup. The request schema carries the data ranges from config.toml, a Literal for every categorical field and extra="forbid"; the response returns a probability in [0, 1] and a decision."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.config import load_config, resolve

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    metrics = json.loads(resolve(cfg["paths"]["metrics"]).read_text())
    STATE["model"] = joblib.load(resolve(cfg["paths"]["model"]))
    STATE["threshold"] = float(metrics["threshold"])
    STATE["model_name"] = metrics.get("chosen_model", "risklens")
    yield
    STATE.clear()


app = FastAPI(title="RiskLens Deployed ML Decision Service", version="1.0.0",
              lifespan=lifespan)


class CustomerRequest(BaseModel):
    """One customer at the moment the campaign decides whether to call."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=95, description="age in years, data range 18-95")
    balance: int = Field(ge=-8019, le=102127, description="average yearly balance in euros")
    day: int = Field(ge=1, le=31, description="day of the last contact in the campaign")
    campaign: int = Field(ge=1, le=63, description="contacts during this campaign, including this one")
    pdays: int = Field(ge=-1, le=871, description="days since the previous campaign contact, -1 if none")
    previous: int = Field(ge=0, le=275, description="contacts before this campaign")
    job: Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
                 "retired", "self-employed", "services", "student", "technician",
                 "unemployed", "unknown"]
    marital: Literal["divorced", "married", "single"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: Literal["no", "yes"]
    housing: Literal["no", "yes"]
    loan: Literal["no", "yes"]
    contact: Literal["cellular", "telephone", "unknown"]
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                   "oct", "nov", "dec"]
    poutcome: Literal["failure", "other", "success", "unknown"]


class DecisionResponse(BaseModel):
    probability: float = Field(ge=0.0, le=1.0, description="probability the customer subscribes")
    decision: Literal["contact", "do_not_contact"]
    threshold_used: float = Field(ge=0.0, le=1.0)


def log_prediction(request: CustomerRequest, probability: float, decision: str) -> None:
    """Append one scored request to the prediction log that the drift monitor reads."""
    cfg = load_config()
    path = Path(os.environ.get("RISKLENS_PREDICTION_LOG") or resolve(cfg["paths"]["prediction_log"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "features": request.model_dump(),
        "output": {
            "probability": round(probability, 6),
            "threshold": STATE["threshold"],
            "decision": decision,
            "model": STATE.get("model_name", "risklens"),
        },
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.post("/predict", response_model=DecisionResponse)
def predict(request: CustomerRequest) -> DecisionResponse:
    cfg = load_config()
    columns = cfg["data"]["numeric"] + cfg["data"]["categorical"]
    frame = pd.DataFrame([request.model_dump()])[columns]
    probability = float(STATE["model"].predict_proba(frame)[0, 1])
    threshold = STATE["threshold"]
    decision = "contact" if probability >= threshold else "do_not_contact"
    log_prediction(request, probability, decision)
    return DecisionResponse(
        probability=round(probability, 6),
        decision=decision,
        threshold_used=threshold,
    )
