"""Score one customer and append the decision to the prediction log. python -m src.predict --age 41 --balance 1200 --campaign 2 --job management ... Every call is appended to reports/predictions.jsonl with a timestamp, the inputs, the probability and the decision, which is what the drift monitor and the retraining checklist read."""

from __future__ import annotations

import argparse
import json
import time

import joblib
import pandas as pd

from src.config import load_config, resolve


def score(payload: dict) -> dict:
    cfg = load_config()
    model = joblib.load(resolve(cfg["paths"]["model"]))
    metrics = json.loads(resolve(cfg["paths"]["metrics"]).read_text())
    threshold = float(metrics["threshold"])
    columns = cfg["data"]["numeric"] + cfg["data"]["categorical"]
    frame = pd.DataFrame([payload])[columns]
    probability = float(model.predict_proba(frame)[0, 1])
    record = {
        "scored_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "features": payload,
        "output": {
            "probability": round(probability, 6),
            "threshold": threshold,
            "decision": "contact" if probability >= threshold else "do_not_contact",
            "model": metrics["chosen_model"],
        },
    }
    log_path = resolve(cfg["paths"]["prediction_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--age", type=int, default=41)
    parser.add_argument("--balance", type=int, default=1200)
    parser.add_argument("--day", type=int, default=12)
    parser.add_argument("--campaign", type=int, default=2)
    parser.add_argument("--pdays", type=int, default=-1)
    parser.add_argument("--previous", type=int, default=0)
    parser.add_argument("--job", default="management")
    parser.add_argument("--marital", default="married")
    parser.add_argument("--education", default="tertiary")
    parser.add_argument("--default", dest="default_flag", default="no")
    parser.add_argument("--housing", default="yes")
    parser.add_argument("--loan", default="no")
    parser.add_argument("--contact", default="cellular")
    parser.add_argument("--month", default="may")
    parser.add_argument("--poutcome", default="unknown")
    args = parser.parse_args()
    payload = {
        "age": args.age, "balance": args.balance, "day": args.day,
        "campaign": args.campaign, "pdays": args.pdays, "previous": args.previous,
        "job": args.job, "marital": args.marital, "education": args.education,
        "default": args.default_flag, "housing": args.housing, "loan": args.loan,
        "contact": args.contact, "month": args.month, "poutcome": args.poutcome,
    }
    print(json.dumps(score(payload), indent=2))


if __name__ == "__main__":
    main()
