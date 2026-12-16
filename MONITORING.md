# Monitoring, drift and retraining

## Three levels

| Level | Signal | Source | Alert |
| --- | --- | --- | --- |
| Service | request rate, latency p95, 5xx rate, 422 rate | the API access log | 5xx above 1%, 422 above 10% (a spike means a client is sending the old schema) |
| Data | per-feature PSI and KS against the training reference | `monitoring/drift_check.py`, run weekly on the last 30 days of scored requests | PSI at or above 0.20, or a KS p-value below 0.01 with a statistic above 0.10 |
| Model | rolling precision, recall and realised cost, joined to outcomes once the campaign closes | `reports/predictions.jsonl` joined to the subscription results | rolling cost 20% above the 7,289-unit test cost, or realised precision below 0.12 (the threshold's break-even rate) |

## What the drift check actually does

`python -m monitoring.drift_check` compares a batch against
`reports/drift_reference.json`, which training writes: per numeric feature the
mean, the standard deviation, ten decile edges and a 2,000-value sample. It
computes **PSI** over the decile bins and a two-sample **KS** test, and labels each
feature `OK`, `watch` or `DRIFT`.

Measured here, on 2,000 sampled rows:

| Batch | PSI (balance) | KS (balance) | Status |
| --- | --- | --- | --- |
| unchanged | 0.0048 | 0.000 | OK |
| balance x 2 | 0.1227 | 0.152 (p = 1.4e-20) | watch |
| balance x 5 | **0.6783** | 0.3325 | **DRIFT** |

**A finding worth keeping:** on a heavy-tailed feature like `balance`, PSI with ten
decile bins is conservative, because the top bin is unbounded and absorbs a large
multiplicative shift. The KS test sees the same shift immediately. That is why the
alert rule uses both, and why "PSI below 0.2" on its own would have missed a
doubling of every balance in the batch.

## Safe logging

The prediction log keeps the inputs, the probability, the threshold and the
decision, with a UTC timestamp. It holds no name, no account number and no contact
detail, because the dataset has none. If this ran on real customers, the log would
need a retention limit and a lawful basis, and the features would need a
minimisation review before the first request.

## Retraining checklist

1. **Trigger**: a `DRIFT` status on a feature that matters, a realised cost 20% above target, or a new category appearing in a `Literal` field (the API will reject it, which shows up as a 422 spike).
2. **Refit**: `python -m src.train` on refreshed data. Every candidate is logged to MLflow; the final run carries the test metrics and the artifact.
3. **Compare**: check the new run against the incumbent in the MLflow UI, or with the run query in `src/train.py`'s experiment. Do not promote on CV alone.
4. **Check the threshold again**: the cost-based threshold moves with the base rate. If the subscriber rate changed, the old 0.05 may no longer be the cheapest policy.
5. **Promote**: replace `models/risklens.joblib` and `reports/metrics.json`, restart the service, and record the new run id.
6. **Roll back**: redeploy the previous image tag, which pins the previous model file. Keep the last two tags available.

## What is missing

There is no scheduler and no live traffic here, so the monitor is a script that
runs on demand, not a cron job. The prediction log is written by `src/predict.py`
and by nothing else; the API does not log yet, which is the first thing to add
before a real deployment.
