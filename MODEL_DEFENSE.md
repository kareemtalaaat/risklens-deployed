# Model defence

Answers to the questions a reviewer should ask about this service.

## Why this dataset, and why this target?

The UCI Bank Marketing file is real campaign data, 45,211 rows, 16 columns, with a
binary outcome and a licence (CC BY 4.0) that allows this use. It has no direct
identifiers. The target is "did this customer subscribe to a term deposit", which
is a decision the business actually makes: whether to spend a call.

## What is the unit of analysis, and what does the model see?

One customer at the moment of a campaign decision. The features are the customer's
profile (age, job, marital status, education, balance, loans), the campaign history
before this decision (contacts so far, days since the last contact, outcome of the
previous campaign) and the timing of the contact.

## What did you deliberately exclude, and why?

**`duration`**, the length of the last call. It is only known after the call
completes, so a model using it cannot decide whether to call. It is excluded in
`config.toml`, asserted out of the feature list in `src/data.py`, and rejected by
the API schema, which is tested. This is the single most important decision in the
project: with `duration` the PR-AUC would be far higher and the service useless.

## How did you choose the model?

Four candidates on the same stratified 5-fold split, by PR-AUC because the positive
rate is 11.7%:

| Model | CV PR-AUC |
| --- | --- |
| prior baseline | 0.1170 |
| logistic regression | 0.4021 ± 0.0084 |
| random forest | 0.4409 ± 0.0128 |
| LightGBM | **0.4466 ± 0.0108** |

The selection rule was written into `config.toml` before the results: a simpler
model wins unless the more complex one's mean PR-AUC beats it by more than one
standard deviation of the **paired** fold-to-fold difference. Pairing the folds is
the right test here, because every model sees the same five splits and most of the
raw spread is fold difficulty rather than model quality.

LightGBM's mean advantage over the forest is 0.0057 against a paired spread of
0.0052, so the pre-registered rule picks LightGBM, narrowly, and the training run
prints the comparison it made (`the best model is lightgbm; no simpler model is
within its noise`). The margin is thin: the forest's own unpaired fold spread is
0.0128, so a reviewer who prefers the simpler model is not being unreasonable.
`selection.noise_multiplier` in `config.toml` is the one dial that changes this;
raising it to 1.5 would select the forest, at about 0.006 PR-AUC.

## Why this threshold?

The cost model says a missed subscriber costs 20 units and a wasted call costs 1,
so a customer is worth calling above 1 / (1 + 20) = **4.8%**. The threshold was
chosen by scanning 0.01 to 0.95 on **out-of-fold training predictions** and taking
the cheapest: **0.05** at 20:1, 0.09 at 10:1, 0.02 at 40:1.

| Policy | Contacted | Precision | Recall | Total cost |
| --- | --- | --- | --- | --- |
| threshold 0.5 | 429 of 9,043 | 0.636 | 0.258 | 15,856 |
| threshold 0.05 | 5,407 of 9,043 | 0.170 | 0.868 | **7,289** |

The cost-optimal policy contacts 60% of the list, which is the arithmetic of a 20:1
ratio against an 11.7% base rate, not a modelling failure. `SCOPING.md` predicted
this before any fitting. The honest framing for the business: the model's value is
in the **ranking** it produces inside whatever capacity the call centre has, and
the threshold is a budget decision as much as a statistical one.

## What would change your mind?

- If the real cost ratio is nearer 5:1, the threshold moves up and the contacted share falls sharply.
- If the campaign's base rate falls, the same threshold contacts fewer people and the break-even moves.
- If `duration` were available before the decision (it is not), the whole feature set would change.

## Where is the model weakest?

It is trained on 2008-2010 Portuguese retail banking data. Behaviour, products and
channels have all moved since. The PR-AUC of 0.465 on the test set is a statement
about that file, not about any bank today. The service should be re-fitted on the
operator's own data before a single call is made, and the drift monitor exists to
say when that has become urgent.

## What is not claimed

- No causal claim: the model does not say a call *causes* a subscription.
- No fairness claim: the dataset has no protected attributes recorded, so a fairness audit is not possible on this file, and none is presented. That is a real limitation of using this dataset, not an oversight.
- No production claim: the API has no authentication, no rate limiting and no logging of its own, and the demo is not deployed.
