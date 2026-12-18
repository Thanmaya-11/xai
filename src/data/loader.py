"""Load raw and processed CICIDS2017 datasets with binary and multi-class labels."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Keep BENIGN at index 0 so binary attack labels are simply (y_multi > 0).
CLASS_NAMES = [
    "BENIGN",
    "DoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Bot",
    "Infiltration",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_raw(filename="CICIDS2017_sample.csv"):
    """Load raw CICIDS2017 CSV with stripped column and label names."""
    df = pd.read_csv(RAW_DIR / filename)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    return df


def load_processed():
    """Return splits, feature names, and class names from data/processed/.

    Returns a dict with keys:
        X_train, X_val, X_test,
        y_train, y_val, y_test,             (multi-class int64, 0=BENIGN)
        y_train_bin, y_val_bin, y_test_bin, (binary int64, 0=BENIGN, 1=ATTACK)
        X_train_smote, y_train_smote,       (SMOTE-balanced train split for tree/MLP training)
        feature_names, class_names
    """
    z = np.load(PROCESSED_DIR / "cicids2017.npz")
    feature_names = json.loads((PROCESSED_DIR / "feature_names.json").read_text())
    class_names = json.loads((PROCESSED_DIR / "class_names.json").read_text())
    return {
        "X_train": z["X_train"],
        "X_val": z["X_val"],
        "X_test": z["X_test"],
        "y_train": z["y_train"],
        "y_val": z["y_val"],
        "y_test": z["y_test"],
        "y_train_bin": (z["y_train"] > 0).astype(np.int64),
        "y_val_bin": (z["y_val"] > 0).astype(np.int64),
        "y_test_bin": (z["y_test"] > 0).astype(np.int64),
        "X_train_smote": z["X_train_smote"],
        "y_train_smote": z["y_train_smote"],
        "feature_names": feature_names,
        "class_names": class_names,
    }


def load_preprocessors():
    """Load saved feature transformation artifacts (medians, selected columns, scaler)."""
    meta = json.loads((PROCESSED_DIR / "preprocess_meta.json").read_text())
    scaler = joblib.load(PROCESSED_DIR / "scaler.pkl")
    return meta, scaler


def transform_raw_features(df_features, meta=None, scaler=None):
    """Apply the exact saved cleaning, signed-log1p, and scaling to raw feature rows."""
    if meta is None or scaler is None:
        meta, scaler = load_preprocessors()
    df = df_features.copy()
    df.columns = df.columns.str.strip()
    selected = meta["feature_names"]
    medians = meta["train_medians"]

    X = df.reindex(columns=selected).replace([np.inf, -np.inf], np.nan)
    for col in selected:
        if X[col].isna().any():
            X[col] = X[col].fillna(medians[col])

    arr = X.to_numpy(dtype=np.float64)
    arr = np.sign(arr) * np.log1p(np.abs(arr))
    return scaler.transform(arr).astype(np.float32)


if __name__ == "__main__":
    df = load_raw()
    print("Raw shape:", df.shape)
    print("\nClass distribution:")
    print(df["Label"].value_counts())
