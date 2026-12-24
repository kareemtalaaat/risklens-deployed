"""Drift tests: the alert fires on a real shift and stays quiet on none."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from monitoring.drift_check import PSI_ALERT, check_batch, psi
from src.config import load_config, resolve


def test_psi_is_zero_for_identical_batches():
    counts = np.array([10, 20, 30, 40])
    assert psi([0, 1, 2, 3, 4], counts, counts) == 0.0


def test_psi_rises_when_the_distribution_moves():
    reference = np.array([10, 20, 30, 40])
    moved = np.array([40, 30, 20, 10])
    assert psi([0, 1, 2, 3, 4], reference, moved) > PSI_ALERT


def test_unchanged_batch_is_ok_and_shifted_batch_is_flagged():
    cfg = load_config()
    reference = json.loads(resolve(cfg["paths"]["drift_reference"]).read_text())
    numeric = cfg["data"]["numeric"]
    rng = np.random.default_rng(3)
    batch = pd.DataFrame({
        column: rng.choice(reference[column]["reference_values"], size=500, replace=True)
        for column in numeric
    })

    quiet = check_batch(reference, batch, numeric)
    assert (quiet["status"] != "DRIFT").all()
    assert (quiet["ks_statistic"] < 0.1).all()

    shifted = batch.copy()
    shifted["balance"] = shifted["balance"] * 5.0
    loud = check_batch(reference, shifted, numeric)
    balance_row = loud[loud["feature"] == "balance"].iloc[0]
    assert balance_row["status"] == "DRIFT"
    assert balance_row["ks_p_value"] < 0.01
