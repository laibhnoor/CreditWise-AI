"""Loading the UCI "Default of Credit Card Clients" dataset.

The dataset circulates in three shapes. `load_raw()` accepts all of them and
returns one standard DataFrame:

1. The original UCI Excel file  -> data/raw/default of credit card clients.xls
   (download: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
2. The Kaggle CSV copy           -> data/raw/UCI_Credit_Card.csv
3. The `ucimlrepo` package       -> downloaded on the fly if nothing is in data/raw/

Standardised output:
* columns named as in config.RAW_FEATURES + config.TARGET ("default")
* PAY_0 renamed to PAY_1 so all six monthly blocks are numbered 1..6
* the ID column dropped
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from . import config

_UCI_ORDER = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0"]
    + [f"PAY_{i}" for i in range(2, 7)]
    + config.BILL_COLS
    + config.PAY_AMT_COLS
)

_TARGET_ALIASES = {
    "default payment next month",
    "default.payment.next.month",
    "default_payment_next_month",
    "y",
    "default",
}


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # ucimlrepo / raw Excel header row 0 use X1..X23 and Y
    if "X1" in df.columns:
        mapping = {f"X{i + 1}": name for i, name in enumerate(_UCI_ORDER)}
        mapping["Y"] = config.TARGET
        df = df.rename(columns=mapping)

    rename = {c: config.TARGET for c in df.columns if c.lower() in _TARGET_ALIASES}
    rename["PAY_0"] = "PAY_1"
    df = df.rename(columns=rename)
    df = df.drop(columns=[c for c in df.columns if c.upper() == "ID"], errors="ignore")

    missing = set(config.RAW_FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")

    df = df[config.RAW_FEATURES + [config.TARGET]]
    return df.apply(pd.to_numeric, errors="raise").astype("int64")


def _find_local_file() -> Path | None:
    candidates = sorted(config.DATA_RAW.glob("*.xls*")) + sorted(config.DATA_RAW.glob("*.csv"))
    return candidates[0] if candidates else None


def load_raw(path: str | Path | None = None, allow_download: bool = True) -> pd.DataFrame:
    """Load and standardise the raw dataset."""
    path = Path(path) if path else _find_local_file()

    if path is not None:
        if path.suffix.lower() in {".xls", ".xlsx"}:
            # The UCI Excel file has a second header row with the real names.
            df = pd.read_excel(path, header=1)
        else:
            df = pd.read_csv(path)
        print(f"Loaded {len(df):,} rows from {path.name}")
        return _standardise(df)

    if not allow_download:
        raise FileNotFoundError(f"No dataset found in {config.DATA_RAW}")

    from ucimlrepo import fetch_ucirepo  # imported lazily: optional dependency

    print("No local file found - downloading from the UCI repository via ucimlrepo ...")
    ds = fetch_ucirepo(id=350)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    out = _standardise(df)
    cache = config.DATA_RAW / "UCI_Credit_Card_ucimlrepo.csv"
    out.to_csv(cache, index=False)
    print(f"Cached a copy to {cache}")
    return out


def file_sha256(path: str | Path) -> str:
    """Fingerprint of a data file, logged to MLflow for reproducibility."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame (independent of the file format it came from)."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


def load_splits() -> dict[str, pd.DataFrame]:
    """Load the train/validation/test splits written by notebook 02."""
    out = {}
    for name in ("train", "val", "test"):
        p = config.DATA_PROCESSED / f"{name}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run notebook 02 first.")
        out[name] = pd.read_parquet(p)
    return out


def xy(df: pd.DataFrame):
    return df.drop(columns=[config.TARGET]), df[config.TARGET]
