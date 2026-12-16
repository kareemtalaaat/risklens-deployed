"""Load the bank marketing file, drop the leakage column, and split.

`duration` is excluded because it is only known after the call: see SCOPING.md.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve


def load() -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_csv(resolve(cfg["paths"]["raw_data"]), sep=";")
    print(f"loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    target = cfg["data"]["target"]
    print(f"target {target}: {(df[target] == cfg['data']['positive_label']).mean():.2%} positive")
    for column in cfg["data"]["excluded_columns"]:
        assert column in df.columns, f"expected {column} in the file"
        df = df.drop(columns=[column])
        print(f"dropped {column}: only known after the call (see SCOPING.md)")
    df[target] = (df[target] == cfg["data"]["positive_label"]).astype(int)
    return df


def features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cfg = load_config()
    columns = cfg["data"]["numeric"] + cfg["data"]["categorical"]
    assert cfg["data"]["excluded_columns"][0] not in columns
    return df[columns], df[cfg["data"]["target"]]


def split(df: pd.DataFrame):
    cfg = load_config()
    train, test = train_test_split(
        df, test_size=float(cfg["split"]["test_size"]),
        stratify=df[cfg["data"]["target"]], random_state=int(cfg["split"]["random_state"]),
    )
    print(f"train {len(train):,} | test {len(test):,}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    frame = load()
    X, y = features(frame)
    print(f"features {list(X.columns)}")
    print(X.describe().T[["min", "max"]].to_string())
    split(frame)
