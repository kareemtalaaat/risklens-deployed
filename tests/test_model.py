"""Model sanity: the loaded pipeline scores valid rows and never sees the leakage column."""

from __future__ import annotations

import joblib
import pandas as pd

from src.config import load_config, resolve

VALID = {
    "age": 41, "balance": 1200, "day": 12, "campaign": 2, "pdays": -1, "previous": 0,
    "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "housing": "yes", "loan": "no",
    "contact": "cellular", "month": "may", "poutcome": "unknown",
}


def load():
    """Return the config and the frozen model the API serves."""
    cfg = load_config()
    return cfg, joblib.load(resolve(cfg["paths"]["model"]))


def frame(cfg, rows):
    """Build a feature frame in the column order the pipeline was fitted on."""
    return pd.DataFrame(rows)[cfg["data"]["numeric"] + cfg["data"]["categorical"]]


def test_probability_is_a_probability():
    cfg, model = load()
    probabilities = model.predict_proba(frame(cfg, [VALID]))[0]
    assert len(probabilities) == 2
    assert abs(float(probabilities.sum()) - 1.0) < 1e-9
    assert 0.0 <= float(probabilities[1]) <= 1.0


def test_the_same_row_scores_the_same_twice():
    cfg, model = load()
    first = float(model.predict_proba(frame(cfg, [VALID]))[0, 1])
    second = float(model.predict_proba(frame(cfg, [VALID]))[0, 1])
    assert first == second


def test_a_batch_scores_row_by_row():
    cfg, model = load()
    rows = [VALID, {**VALID, "age": 25}, {**VALID, "poutcome": "success"},
            {**VALID, "month": "oct"}, {**VALID, "balance": 50000}]
    probabilities = model.predict_proba(frame(cfg, rows))
    assert probabilities.shape == (5, 2)
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()


def test_the_leakage_column_is_not_an_input():
    cfg, model = load()
    used = list(model.named_steps["prep"].feature_names_in_)
    assert "duration" not in used
    assert used == cfg["data"]["numeric"] + cfg["data"]["categorical"]


def test_every_configured_feature_reaches_the_pipeline():
    cfg, model = load()
    used = list(model.named_steps["prep"].feature_names_in_)
    assert len(used) == 15
    assert set(cfg["data"]["numeric"]).issubset(used)
    assert set(cfg["data"]["categorical"]).issubset(used)


def test_extreme_but_valid_values_still_score():
    cfg, model = load()
    rows = [{**VALID, "age": 18, "balance": -8019, "campaign": 1, "pdays": -1},
            {**VALID, "age": 95, "balance": 102127, "campaign": 63, "pdays": 871}]
    probabilities = model.predict_proba(frame(cfg, rows))[:, 1]
    assert len(probabilities) == 2
    assert all(0.0 <= float(value) <= 1.0 for value in probabilities)
