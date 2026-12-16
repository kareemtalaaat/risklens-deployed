"""API tests: the happy path, the refusals, and the decision rule."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import app

VALID = {
    "age": 41, "balance": 1200, "day": 12, "campaign": 2, "pdays": -1, "previous": 0,
    "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "housing": "yes", "loan": "no",
    "contact": "cellular", "month": "may", "poutcome": "unknown",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability_and_decision(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in {"contact", "do_not_contact"}
    assert 0.0 <= body["threshold_used"] <= 1.0


def test_decision_follows_the_threshold(client):
    body = client.post("/predict", json=VALID).json()
    expected = "contact" if body["probability"] >= body["threshold_used"] else "do_not_contact"
    assert body["decision"] == expected


@pytest.mark.parametrize("payload", [
    {**VALID, "job": "astronaut"},
    {**VALID, "age": 17},
    {**VALID, "balance": 999999},
    {**VALID, "month": "May"},
    {**VALID, "duration": 120},
    {k: v for k, v in VALID.items() if k != "poutcome"},
])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_boundary_values_are_accepted(client):
    payload = {**VALID, "age": 18, "balance": -8019, "pdays": -1, "campaign": 1}
    assert client.post("/predict", json=payload).status_code == 200
