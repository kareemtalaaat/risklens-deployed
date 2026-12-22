"""Load config.toml and resolve every path against the project root."""

from __future__ import annotations

from pathlib import Path

try:                
    import tomllib as _toml
except ModuleNotFoundError:               
    import tomli as _toml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.toml", "rb") as handle:
        return _toml.load(handle)


def resolve(relative: str) -> Path:
    return ROOT / relative
