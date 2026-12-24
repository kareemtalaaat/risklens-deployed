"""Service proofs: the model beats the prior, the schema refuses bad input at the named field, and the data helpers hold their edges."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import load_config, resolve
from src.data import features, split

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


@pytest.fixture(autouse=True)
def prediction_log(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("RISKLENS_PREDICTION_LOG", str(path))
    return path


def test_model_beats_the_prior_baseline():
    cfg = load_config()
    metrics = json.loads(resolve(cfg["paths"]["metrics"]).read_text())
    folds = metrics["selection"]["cv_pr_auc"]
    assert metrics["test"]["pr_auc"] > folds["baseline_prior"]["pr_auc_mean"]
    assert metrics["test"]["pr_auc"] > folds["logistic"]["pr_auc_mean"]
    assert metrics["test"]["pr_auc"] > folds["random_forest"]["pr_auc_mean"]


def test_features_returns_only_the_configured_columns():
    cfg = load_config()
    row = {column: 1 for column in cfg["data"]["numeric"]}
    row.update({column: "unknown" for column in cfg["data"]["categorical"]})
    row["duration"] = 999
    row["y"] = 1
    X, y = features(pd.DataFrame([row]))
    assert list(X.columns) == cfg["data"]["numeric"] + cfg["data"]["categorical"]
    assert "duration" not in X.columns
    assert y.tolist() == [1]


def test_features_raises_when_a_configured_column_is_missing():
    with pytest.raises(KeyError):
        features(pd.DataFrame([{"age": 30}]))


def test_split_keeps_the_positive_rate_and_does_not_overlap():
    df = pd.DataFrame({"y": [1] * 100 + [0] * 300})
    train, test = split(df)
    assert len(train) + len(test) == len(df)
    assert abs(train["y"].mean() - 0.25) < 0.05
    assert abs(test["y"].mean() - 0.25) < 0.05
    assert train["y"].sum() + test["y"].sum() == df["y"].sum()


def test_wrong_type_is_refused_with_422_at_the_right_field(client):
    response = client.post("/predict", json=dict(VALID, age="forty one"))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "age"]


def test_out_of_range_is_refused_with_422_at_the_right_field(client):
    response = client.post("/predict", json=dict(VALID, balance=10 ** 9))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "balance"]


def test_missing_field_is_refused_with_422_at_the_right_field(client):
    body = dict(VALID)
    body.pop("month")
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "month"]


def test_unexpected_field_is_refused_with_422_at_the_right_field(client):
    response = client.post("/predict", json=dict(VALID, duration=120))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "duration"]
