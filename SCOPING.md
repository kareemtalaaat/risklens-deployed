# SCOPING: RiskLens Deployed ML Decision Service

Written before any model was fitted, as the capstone brief requires.

## The decision

A retail bank runs an outbound campaign for a term deposit. A call costs money
and a customer who would have subscribed and is not called is lost margin. The
service scores a customer and recommends **contact** or **do not contact**.

| Outcome | Cost (units) | Why |
| --- | --- | --- |
| A subscriber the service does not flag (false negative) | **20** | the expected margin on a term deposit, discounted by the chance the call would have converted |
| A call to someone who would not have subscribed (false positive) | **1** | the agent's time and the customer's patience |

The 20:1 ratio is an assumption to confirm with the business, and the threshold's
sensitivity to it is reported at 10:1, 20:1 and 40:1. At 20:1 the break-even
probability is 1 / (1 + 20) = **4.8%**, which is far below the 11.7% base rate, so
the honest expectation is that the cost-optimal policy contacts a large share of
the list. That is stated up front rather than discovered at the end.

## The dataset

| Item | Value |
| --- | --- |
| Source | UCI Machine Learning Repository, "Bank Marketing" dataset, file `bank-full.csv` |
| Licence | CC BY 4.0, which allows commercial and non-commercial use with attribution |
| Size | **45,211 rows**, 16 input columns, 1 target |
| Target | `y`: has the client subscribed to a term deposit, `yes` / `no`, **11.70% yes** |
| Direct identifiers | none: no name, no account number, no contact detail, only campaign attributes |
| Split | one stratified 80/20 split, `random_state=42`; the test set is used once |
| Metric | PR-AUC as the primary (11.7% positive), ROC-AUC as a secondary, plus the cost at the chosen threshold |

### The leakage trap in this file, and what is done about it

`duration` is the length of the last contact in seconds. It is only known **after**
the call, and it is strongly predictive of the outcome, so a model that uses it
cannot be used to decide *whether* to call. It is **excluded from the features**
and the exclusion is recorded in `config.toml` and tested, so nobody can quietly
add it back. `campaign`, `pdays` and `previous` are kept: they describe contacts
that already happened before this decision.

## The planned baseline and the selection rule

Both were fixed here, before any fitting, so the result cannot choose them.

- **Baseline 1, the prior**: predict the base rate for every customer. It is the
  floor any model has to beat, and its PR-AUC is the positive rate, 0.117.
- **Baseline 2, logistic regression**: one scaled, one-hot encoded pipeline, the
  simplest model that can use the features. It is the candidate a more complex
  model has to beat by more than noise to be worth its complexity.
- **Candidates**: random forest and LightGBM, same folds, same preprocessing, no
  tuning on the test set.
- **Selection rule**: take the highest mean 5-fold cross-validated PR-AUC, but
  prefer the simpler model unless the more complex one's mean exceeds the simpler
  one's by more than **one standard deviation of the fold-to-fold difference**
  (`selection.noise_multiplier = 1.0` in `config.toml`). A tie inside the noise
  band goes to the simpler model.
- **Threshold rule**: scan 0.01 to 0.95 on out-of-fold training predictions,
  minimising `20 x FN + 1 x FP`, with the same scan repeated at 10:1 and 40:1 to
  show how much the answer depends on the cost ratio. The test set is not used to
  pick it.

## Scope

In scope: a reproducible training pipeline driven by `config.toml`, at least five
tracked MLflow runs, a cost-based threshold chosen on out-of-fold training
predictions, one test evaluation, a validated FastAPI endpoint, a Streamlit demo,
a non-root container, a prediction log, a drift script, a retraining checklist and
a written defence of the modelling choices.

Out of scope, and stated rather than implied: any claim about a real bank's
customers, any causal claim about why a customer subscribes, and any promise that
a call converts. The model ranks; the campaign decides.
