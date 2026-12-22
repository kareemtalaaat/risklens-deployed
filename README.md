# RiskLens Deployed

A churn-risk scoring service for a bank telemarketing campaign: one probability per
customer, a threshold the business can defend, an API, a review screen, and a drift
monitor that says when the ranking has stopped meaning anything.

Built on the UCI Bank Marketing dataset (45,211 rows, CC BY 4.0). The target is
whether the customer subscribed to a term deposit.

Deck: [reports/risklens-deployed-deck.pdf](reports/risklens-deployed-deck.pdf) (8 slides)

## Results

| Model (5-fold CV, PR-AUC) | Mean | SD |
| --- | --- | --- |
| prior baseline | 0.1170 | 0.0001 |
| logistic regression | 0.4021 | 0.0084 |
| random forest | 0.4409 | 0.0128 |
| LightGBM | **0.4466** | 0.0108 |

Held-out test set (9,043 rows): **PR-AUC 0.4650**, ROC-AUC 0.8011.

Cost model: a missed subscriber costs 20, a wasted call costs 1, so the break-even
probability is 1/(1+20) = 4.8%. The threshold was picked on out-of-fold training
predictions, never on test.

| Policy | Contacted | Precision | Recall | Total cost |
| --- | --- | --- | --- | --- |
| threshold 0.50 | 429 (4.7%) | 0.636 | 0.258 | 15,856 |
| threshold 0.05 (cost-optimal) | 5,407 (59.8%) | 0.170 | 0.868 | **7,289** |

## The leakage decision

`duration`, the length of the last call, is **excluded**. It is only known after the
call ends, so a model that uses it cannot decide whether to call. It is dropped in
`config.toml`, asserted out of the feature list in `src/data.py`, and rejected by the
API schema, with a test that proves the rejection. `MODEL_DEFENSE.md` explains why
this is the most important line in the project.

## Layout

```
config.toml            data paths, split, model grid, selection rule, cost model, thresholds
src/config.py          typed config loader
src/data.py            load, clean, split; asserts the leakage columns are absent
src/train.py           CV over 4 candidates, pre-registered selection rule, cost scan, MLflow runs
src/api.py             FastAPI: GET /health, POST /predict
src/predict.py         batch scoring -> reports/predictions.jsonl
monitoring/drift_check.py  PSI + KS against a stored reference; exit 1 on DRIFT
streamlit_app.py       single-customer review screen
scripts/make_deck.py   builds reports/risklens-deployed-deck.pdf from the run artefacts
tests/                 13 tests: API schema and leakage rejection, drift logic
```

## Run it

```bash
pip install -r requirements.txt          # serving only: the API and the Streamlit screen
pip install -r requirements-dev.txt      # adds training, drift and test dependencies
# data/raw/bank-additional-full.csv from
# https://archive.ics.uci.edu/dataset/222/bank+marketing
python -m src.train                 # ~100 s on one CPU core; writes models/, reports/, mlflow.db
uvicorn src.api:app --port 8000     # interactive docs at /docs
streamlit run streamlit_app.py      # review screen on 8501
PYTHONPATH=. python monitoring/drift_check.py   # prints PSI/KS tables, exit 1 on DRIFT
python -m pytest -q
```

Example request (a real row from the file, sent to a locally running server):

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "age": 42, "job": "entrepreneur", "marital": "divorced", "education": "tertiary",
  "default": "yes", "balance": 2, "housing": "yes", "loan": "no",
  "contact": "unknown", "day": 5, "month": "may", "campaign": 1,
  "pdays": -1, "previous": 0, "poutcome": "unknown"
}'
# {"probability":0.028408,"decision":"do_not_contact","threshold_used":0.05}
```

The schema forbids extra fields, so `duration` cannot be smuggled in, and it rejects
values outside the ranges seen in training (for example `pdays` above 871).

## Monitoring

`monitoring/drift_check.py` compares a batch against `reports/drift_reference.json`
(PSI per feature, statuses OK < 0.10, watch < 0.25, DRIFT above; KS statistic and
p-value as a second opinion). Measured on this run: unchanged batch stays OK on every
feature; a simulated 2x shift in `balance` gives PSI 0.1227 (watch); 5x gives 0.6783
(DRIFT). `MONITORING.md` lists the retraining triggers and what the monitor does not
cover.

## What is not claimed

- **No public demo, and the container was not run.** This build machine has no Docker
  daemon and no deployment target. The `Dockerfile` and the Streamlit app are in the
  repo; the app served HTTP 200 locally, the image was never built.
- **No fairness audit.** The dataset records no protected attributes, so one is not
  possible on this file. That is a limitation of the data, not an omission.
- **No causal claim.** A high probability is not evidence that a call causes a
  subscription.
- **No production hardening.** The API has no auth, no rate limiting, no request
  logging of its own.
- **The model choice is narrow.** LightGBM beats the forest by 0.0057 PR-AUC against a
  paired fold spread of 0.0052. `selection.noise_multiplier` in `config.toml` is the
  one dial that flips it; `MODEL_DEFENSE.md` states the case for the simpler model.
- **The data is 2008-2010 Portuguese retail banking.** Refit on operator data before a
  single call is made.

## Docs

- `SCOPING.md` - the decision this service serves, written before any fitting
- `MODEL_DEFENSE.md` - why this data, this target, this exclusion, this threshold
- `MONITORING.md` - signals, thresholds, retraining triggers
- `reports/risklens-deployed-deck.pdf` - 8-slide summary
- `docs/openapi.json` - the API schema
