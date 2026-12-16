"""Drift check: PSI and KS against the training reference.

    python -m monitoring.drift_check

Compares a batch of recent feature values against the reference written by
training (mean, standard deviation, decile bins and a 2,000-value sample per
numeric feature). Two simulated shifts of `balance` show the two tests disagreeing
in a way worth knowing about: PSI with ten decile bins is conservative on a
heavy-tailed feature, while the KS test fires immediately.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.config import load_config, resolve

PSI_WATCH = 0.10
PSI_ALERT = 0.20


def psi(reference_bins: list[float], reference_counts: np.ndarray,
        current_counts: np.ndarray) -> float:
    """Population stability index between two count vectors over the same bins."""
    ref = reference_counts / reference_counts.sum()
    cur = current_counts / max(current_counts.sum(), 1)
    ref = np.where(ref == 0, 1e-6, ref)
    cur = np.where(cur == 0, 1e-6, cur)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check_batch(reference: dict, batch: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    rows = []
    for column in numeric:
        bins = np.array(reference[column]["bins"])
        bins = np.unique(bins)  # duplicated edges break the histogram
        reference_values = np.array(reference[column]["reference_values"])
        ref_counts, _ = np.histogram(reference_values, bins=bins)
        cur_counts, _ = np.histogram(batch[column].dropna().to_numpy(), bins=bins)
        index = psi(bins.tolist(), ref_counts, cur_counts)
        ks = stats.ks_2samp(reference_values, batch[column].dropna().to_numpy())
        rows.append({
            "feature": column, "psi": round(index, 4), "ks_statistic": round(float(ks.statistic), 4),
            "ks_p_value": float(ks.pvalue),
            "status": "DRIFT" if index >= PSI_ALERT else ("watch" if index >= PSI_WATCH else "OK"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    reference = json.loads(resolve(cfg["paths"]["drift_reference"]).read_text())
    raw = pd.read_csv(resolve(cfg["paths"]["raw_data"]), sep=";")
    numeric = cfg["data"]["numeric"]
    recent = raw[numeric].sample(n=2000, random_state=7)

    print("unchanged batch:")
    print(check_batch(reference, recent, numeric).to_string(index=False))
    for factor in (2.0, 5.0):
        shifted = recent.copy()
        shifted["balance"] = shifted["balance"] * factor
        print(f"\nsimulated {factor:g}x shift in balance:")
        print(check_batch(reference, shifted, numeric).to_string(index=False))


if __name__ == "__main__":
    main()
