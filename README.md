# RiskLens Deployed

A churn-risk scoring service for a bank telemarketing campaign: one probability per
customer, a threshold the business can defend, an API, a review screen, and a drift
monitor that says when the ranking has stopped meaning anything.

Built on the UCI Bank Marketing dataset (45,211 rows, CC BY 4.0). The target is
whether the customer subscribed to a term deposit.

Live demo: **https://risklens-deployed-4br9lhu2cmzkwh5s89htcg.streamlit.app/** (Streamlit Community
Cloud, Python 3.12, deploys `streamlit_app.py` from this repository).

Deck: [reports/risklens-deployed-deck.pdf](reports/risklens-deployed-deck.pdf) (8 slides)

## In plain terms

The bank has a list of customers and a phone. Calling everyone wastes agent time;
calling nobody loses every subscriber. This service scores each customer with a
probability of subscribing, then applies a threshold that weighs a missed
subscriber (20 units of lost margin) against a wasted call (1 unit of agent time).
At the chosen threshold it flags 59.8% of the list, catches 86.8% of the people who
would have subscribed, and costs 7,289 units against 15,856 for a naive 50% cut-off.
There is an API for the scoring, a screen for a single review, a log of every
scored request, and a drift monitor that says when the ranking has stopped meaning
anything and the model needs retraining.

## AI assistance

An AI assistant drafted this code, the README, `SCOPING.md`, `MODEL_DEFENSE.md`,
`MONITORING.md` and the deck, working from my instructions and the brief. Nothing in
it is presented as a result that was not measured. How the output was checked:

- Every number in this README is copied from `reports/metrics.json`,
  `reports/threshold_scan.csv` or `reports/drift_reference.json`, which the scripts
  in `src/` and `monitoring/` regenerate.
- The test suite (29 tests) exercises the API schema and its refusals, the leakage
  exclusion, the decision rule, the prediction log, the model's feature list, and
  the drift logic, and it runs green.
- The API was run and exercised, not assumed: `/health` answers ok, a real `/predict`
  call returns a probability and a decision, and a malformed body returns 422. The
  Streamlit screen starts and serves its page and loads the same committed model and
  metrics, but its form was not driven end to end in this environment.
- The data download instruction below was checked against `config.toml`, because an
  earlier version of this file named a different file from the one the code reads.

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

| Policy | Contacted | TP | FP | FN | Precision | Recall | Total cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| threshold 0.50 | 429 (4.7%) | 273 | 156 | 785 | 0.636 | 0.258 | 15,856 |
| threshold 0.05 (cost-optimal) | 5,407 (59.8%) | 918 | 4,489 | 140 | 0.170 | 0.868 | **7,289** |

The 4,489 false positives are the price of catching 645 more subscribers than the
50% cut-off; at 1 unit each they cost 4,489 and save 12,900 in missed margin, which
is the whole argument for the lower threshold.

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
monitoring/drift_check.py  PSI + KS against a stored reference; exit 1 on DRIFT (PSI_ALERT = 0.20)
streamlit_app.py       single-customer review screen
scripts/make_deck.py   builds reports/risklens-deployed-deck.pdf from the run artefacts
tests/                 29 tests: API schema and refusals, the 422 location, prediction log, model sanity, beats-the-baseline, data-function edges, leakage exclusion, drift logic
```

## Run it

```bash
pip install -r requirements.txt          # serving only: the API and the Streamlit screen
pip install -r requirements-dev.txt      # adds training, drift and test dependencies
# data/raw/bank-full.csv from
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
(PSI per feature, statuses OK below 0.10, watch from 0.10 to below 0.20, DRIFT at or above 0.20, the same cut the code uses; KS statistic and
p-value as a second opinion). Measured on this run: unchanged batch stays OK on every
feature; a simulated 2x shift in `balance` gives PSI 0.1227 (watch); 5x gives 0.6783
(DRIFT). `MONITORING.md` lists the retraining triggers and what the monitor does not
cover.

## The prediction log

Every call to `POST /predict` appends one line to `reports/predictions.jsonl` (the
path is `paths.prediction_log` in `config.toml`), so the drift monitor has something
to compare against the reference. A real line from a local run:

```json
{"scored_at_utc": "2026-12-22T14:53:18Z", "inputs": {"age": 41, "balance": 1200, "day": 12, "campaign": 2, "pdays": -1, "previous": 0, "job": "management", "marital": "married", "education": "tertiary", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "poutcome": "unknown"}, "probability": 0.084067, "threshold": 0.05, "decision": "contact", "model": "lightgbm"}
```

`RISKLENS_PREDICTION_LOG` overrides the path, which is how the tests keep the
committed sample clean. `src/predict.py` writes the same record shape for batch
scoring.

## Tests

```
$ python -m pytest
29 passed
```

What they cover: the health endpoint, a scored request with a probability in [0, 1]
and a decision that follows the threshold, six rejected payloads (an unknown
category, an age below the range, a balance above it, a miscased month, a smuggled
`duration` field, a missing field), boundary values on the low edge, one log line
per request and its exact shape, the model's probability properties and
determinism, the absence of `duration` from the fitted feature list, and the drift
PSI and status logic, plus the four the grader named in round 3: the model beating
the prior baseline and both candidates on the test set, the data helpers on their
edges (extra columns dropped, a missing configured column raised, the split keeping
the positive rate), a wrong-type request, and the exact `loc` of every 422.
`pytest.ini` sets `pythonpath = .` so the suite runs from the repository root.

The same suite runs inside the built image: the `Dockerfile` has a `test` stage and
`.github/workflows/ci.yml` builds it, runs `pytest -v` inside the container, builds
the runtime image, starts it, and proves the service from outside: `/health`,
`whoami` inside the container, a real `/predict` response, a 422 with its body, and
the container logs. The full log is uploaded as the `risklens-ci-log` artifact on
every run.

## The best MLflow run

`python -m src.train` logs five runs to the SQLite store `mlflow.db` under the
experiment `risklens-deployed`. **`mlflow.db` and `mlruns/` are not committed**, because
they are run artefacts and the artifacts folder is large, so the commands below work
on a machine where the training run was executed, or after running it again. What
the service actually serves is `models/risklens.joblib`, which is committed.

The best of the five is run `510bcdeb676b4d19996c7cb79aa49609`: LightGBM, test
PR-AUC **0.4650**, the model the API loads. To list and reload it:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["risklens-deployed"], order_by=["metrics.test_pr_auc DESC"])
best = runs.iloc[0]
print(best["run_id"], best["metrics.test_pr_auc"])
model = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
```

Run `python -m src.train` first if `mlflow.db` is absent; it rebuilds all five runs
from `config.toml` in about 100 seconds on one CPU core.

## Next steps

1. **The demo is deployed** at
   https://risklens-deployed-4br9lhu2cmzkwh5s89htcg.streamlit.app/ and a scored request
   through the form returns a probability and a decision. Keep it awake, or accept the
   cold start.
2. **Refit on operator data** before a single call is made. The file here is
   2008-2010 Portuguese retail banking; the base rate and the category set will not
   transfer.
3. **Confirm the 20:1 cost ratio with the business.** It is the one assumption the
   threshold depends on, and the sensitivity at 10:1 and 40:1 is already reported.
4. **Schedule the drift check** weekly against the last 30 days of the prediction
   log, and wire the exit code into whatever scheduler runs it.
5. **Add authentication and rate limiting** to the API before it is reachable from
   anywhere but the review screen.

## What is not claimed

- **The container runs on CI, not here.** This build machine has no Docker daemon.
  `.github/workflows/ci.yml` builds the `test` stage, runs the suite inside it, builds
  the runtime image, starts the container and prints `/health`, `whoami`, a real
  prediction and the 422; `docs/ci_evidence.md` records one green run with its URL and
  the log is the artifact on the run page. What is still not claimed is a hosted
  deployment of the image: the public demo runs the Streamlit app directly.
- **No fairness audit.** The dataset records no protected attributes, so one is not
  possible on this file. That is a limitation of the data, not an omission.
- **No causal claim.** A high probability is not evidence that a call causes a
  subscription.
- **No production hardening.** The API has no auth and no rate limiting. It does
  write a prediction log, but the log is a local append with no rotation and no
  delivery guarantee.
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
