"""Train, compare, choose, set the threshold on out-of-fold predictions, score once.

    python -m src.train

Every candidate is logged to MLflow as its own run with cross-validated metrics
only; the final model gets a run with the single test evaluation and the artifact.
"""

from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import data
from src.config import load_config, resolve

SIMPLICITY_ORDER = ["baseline_prior", "logistic", "random_forest", "lightgbm"]


def preprocessor(cfg: dict) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), cfg["data"]["numeric"]),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         cfg["data"]["categorical"]),
    ])


def candidates(cfg: dict) -> dict:
    rf = cfg["models"]["random_forest"]
    gb = cfg["models"]["lightgbm"]
    lr = cfg["models"]["logistic"]
    return {
        "baseline_prior": Pipeline([("prep", preprocessor(cfg)),
                                    ("model", DummyClassifier(strategy="prior"))]),
        "logistic": Pipeline([("prep", preprocessor(cfg)),
                              ("model", LogisticRegression(C=float(lr["C"]),
                                                           max_iter=int(lr["max_iter"]),
                                                           random_state=42))]),
        "random_forest": Pipeline([("prep", preprocessor(cfg)),
                                   ("model", RandomForestClassifier(
                                       n_estimators=int(rf["n_estimators"]),
                                       max_depth=int(rf["max_depth"]),
                                       min_samples_leaf=int(rf["min_samples_leaf"]),
                                       n_jobs=int(rf["n_jobs"]), random_state=42))]),
        "lightgbm": Pipeline([("prep", preprocessor(cfg)),
                              ("model", lgb.LGBMClassifier(
                                  n_estimators=int(gb["n_estimators"]),
                                  learning_rate=float(gb["learning_rate"]),
                                  num_leaves=int(gb["num_leaves"]),
                                  random_state=42, verbose=-1))]),
    }


def cost_at(y_true, proba, threshold, cost_fn, cost_fp) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "total_cost": float(fn * cost_fn + fp * cost_fp),
        "contacted": int(pred.sum()),
        "contact_rate": float(pred.mean()),
    }


def best_threshold(y_true, proba, cost_fn, cost_fp):
    grid = np.round(np.arange(0.01, 0.96, 0.01), 2)
    rows = [cost_at(y_true, proba, t, cost_fn, cost_fp) for t in grid]
    table = pd.DataFrame(rows)
    best = table.loc[table["total_cost"].idxmin()]
    return float(best["threshold"]), table


def main() -> None:
    cfg = load_config()
    frame = data.load()
    train, test = data.split(frame)
    X_train, y_train = data.features(train)
    X_test, y_test = data.features(test)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_registry_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    cv = StratifiedKFold(n_splits=int(cfg["cv"]["n_splits"]), shuffle=True,
                         random_state=int(cfg["cv"]["random_state"]))
    results = {}
    for name, pipe in candidates(cfg).items():
        pr = cross_val_score(pipe, X_train, y_train, cv=cv,
                             scoring="average_precision", n_jobs=1)
        roc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        results[name] = {"pr_auc_mean": float(pr.mean()), "pr_auc_std": float(pr.std()),
                         "roc_auc_mean": float(roc.mean()), "roc_auc_std": float(roc.std()),
                         "folds": [float(x) for x in pr]}
        print(f"{name:15s} PR-AUC {pr.mean():.4f} +/- {pr.std():.4f} | "
              f"ROC-AUC {roc.mean():.4f} +/- {roc.std():.4f}")
        with mlflow.start_run(run_name=f"candidate-{name}"):
            mlflow.set_tag("model_type", name)
            mlflow.set_tag("stage", "candidate_cv")
            mlflow.log_params({"cv_folds": cfg["cv"]["n_splits"],
                               "test_size": cfg["split"]["test_size"],
                               "model": name})
            mlflow.log_metrics({"cv_pr_auc": float(pr.mean()),
                                "cv_pr_auc_std": float(pr.std()),
                                "cv_roc_auc": float(roc.mean())})

    best_name = max(results, key=lambda n: results[n]["pr_auc_mean"])
    best = results[best_name]["pr_auc_mean"]
    chosen = best_name
    for name in SIMPLICITY_ORDER:  # simpler models get the benefit of the doubt
        if name == best_name:
            print(f"the best model is {best_name}; no simpler model is within its noise")
            break
        diff = best - results[name]["pr_auc_mean"]
        fold_diff = np.array(results[best_name]["folds"]) - np.array(results[name]["folds"])
        noise = float(cfg["selection"]["noise_multiplier"]) * float(fold_diff.std(ddof=1))
        if diff <= noise:
            chosen = name
            print(f"{name} is within the fold noise of {best_name} "
                  f"(gap {diff:.4f} <= {noise:.4f}) -> choosing {name}")
            break
    print(f"chosen model: {chosen}")

    model = candidates(cfg)[chosen].fit(X_train, y_train)

    oof = cross_val_predict(candidates(cfg)[chosen], X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=1)[:, 1]
    threshold, scan = best_threshold(y_train.to_numpy(), oof,
                                     float(cfg["cost"]["cost_false_negative"]),
                                     float(cfg["cost"]["cost_false_positive"]))
    scan.to_csv(resolve("reports/threshold_scan.csv"), index=False)
    sensitivity = []
    for fn_cost in cfg["cost"]["sensitivity"]:
        t, _ = best_threshold(y_train.to_numpy(), oof, float(fn_cost),
                              float(cfg["cost"]["cost_false_positive"]))
        sensitivity.append({"cost_false_negative": float(fn_cost),
                            "cost_false_positive": float(cfg["cost"]["cost_false_positive"]),
                            "best_threshold": t})
    pd.DataFrame(sensitivity).to_csv(resolve("reports/threshold_sensitivity.csv"), index=False)
    print(pd.DataFrame(sensitivity).to_string(index=False))

    proba = model.predict_proba(X_test)[:, 1]
    at_half = cost_at(y_test.to_numpy(), proba, 0.5,
                      float(cfg["cost"]["cost_false_negative"]),
                      float(cfg["cost"]["cost_false_positive"]))
    at_threshold = cost_at(y_test.to_numpy(), proba, threshold,
                           float(cfg["cost"]["cost_false_negative"]),
                           float(cfg["cost"]["cost_false_positive"]))
    metrics = {
        "chosen_model": chosen,
        "selection": {"best_cv_model": best_name, "cv_pr_auc": results},
        "test": {
            "pr_auc": float(average_precision_score(y_test, proba)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "at_0.5": at_half, "at_threshold": at_threshold,
            "n_test": int(len(y_test)),
        },
        "threshold": threshold,
        "cost": cfg["cost"],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = resolve(cfg["paths"]["metrics"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    joblib.dump(model, resolve(cfg["paths"]["model"]))
    print(f"test PR-AUC {metrics['test']['pr_auc']:.4f} | at 0.5: cost {at_half['total_cost']:,.0f} "
          f"| at {threshold:.2f}: cost {at_threshold['total_cost']:,.0f}")

    # a drift reference: the training distribution the monitor compares against
    rng = np.random.default_rng(int(cfg["split"]["random_state"]))
    reference = {}
    for column in cfg["data"]["numeric"]:
        values = X_train[column].dropna().to_numpy()
        sample = rng.choice(values, size=min(2000, len(values)), replace=False)
        reference[column] = {
            "mean": float(np.mean(values)), "std": float(np.std(values)),
            "bins": np.quantile(values, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]).tolist(),
            "reference_values": sample.tolist(),
        }
    resolve(cfg["paths"]["drift_reference"]).write_text(json.dumps(reference, indent=2) + "\n")

    with mlflow.start_run(run_name=f"final-{chosen}"):
        mlflow.set_tag("model_type", chosen)
        mlflow.set_tag("stage", "final")
        mlflow.log_params({"chosen_model": chosen, "threshold": threshold,
                           "cost_false_negative": cfg["cost"]["cost_false_negative"],
                           "cost_false_positive": cfg["cost"]["cost_false_positive"]})
        mlflow.log_metrics({"test_pr_auc": metrics["test"]["pr_auc"],
                            "test_roc_auc": metrics["test"]["roc_auc"],
                            "test_cost_at_threshold": at_threshold["total_cost"],
                            "test_cost_at_0_5": at_half["total_cost"],
                            "test_precision": at_threshold["precision"],
                            "test_recall": at_threshold["recall"]})
        mlflow.log_artifact(str(out), artifact_path="reports")
        mlflow.sklearn.log_model(
            model, name="model",
            # mlflow 3.x refuses to pickle a pipeline that holds a LightGBM
            # booster unless the types are declared safe; these are the types
            # scikit-learn and lightgbm produce, nothing third-party
            skops_trusted_types=["collections.OrderedDict", "lightgbm.basic.Booster",
                                 "lightgbm.sklearn.LGBMClassifier", "numpy.dtype"],
        )
        run_id = mlflow.active_run().info.run_id
    print(f"mlflow final run: {run_id}")


if __name__ == "__main__":
    main()
