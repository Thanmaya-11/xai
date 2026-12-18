"""IDS-ML preprocessing pipeline for CICIDS2017.

Steps (zero test leakage - all statistics fitted on training split only):
1. Strip whitespace, replace +-inf with NaN, deduplicate identical flow records.
2. Stratified 70% train / 15% validation / 15% test split.
3. Impute NaNs using training medians; remove zero-variance and duplicate/highly-collinear
   (|r| > 0.98) columns so XAI attributions are not split across redundant features.
4. Rank remaining features by ExtraTrees importance on train (retaining top features).
5. Apply smooth signed-log1p transform (handles heavy-tailed byte/rate counts and -1 flags)
   followed by StandardScaler fitted on train only.
6. Generate a SMOTE-balanced training variant (capping oversampling cleanly) for minority
   attack classes (Infiltration, PortScan, Bot, BruteForce, WebAttack).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.loader import CLASS_NAMES, CLASS_TO_IDX, PROCESSED_DIR, load_raw

SEED = 42
CORR_THRESHOLD = 0.98


def _drop_redundant_columns(X_train_df, corr_threshold=CORR_THRESHOLD):
    """Drop zero-variance, exact-duplicate, and highly collinear columns using train only."""
    # 1. Constant columns
    non_const = [c for c in X_train_df.columns if X_train_df[c].nunique(dropna=True) > 1]
    X = X_train_df[non_const]

    # 2. Exact duplicate columns
    dedup_cols = []
    seen = {}
    for c in X.columns:
        sig = tuple(X[c].to_numpy())
        if sig not in seen:
            seen[sig] = c
            dedup_cols.append(c)
    X = X[dedup_cols]

    # 3. High Pearson correlation filter (IDS-ML redundancy reduction)
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = {col for col in upper.columns if (upper[col] > corr_threshold).any()}
    kept = [c for c in dedup_cols if c not in to_drop]
    return kept


def _signed_log1p(arr):
    return np.sign(arr) * np.log1p(np.abs(arr))


def main():
    df = load_raw()
    df = df.drop_duplicates().reset_index(drop=True)

    unknown = set(df["Label"]) - set(CLASS_TO_IDX)
    if unknown:
        raise ValueError(f"Unexpected labels in dataset: {unknown}")

    y = df["Label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    X_df = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan)

    # 70% train / 15% val / 15% test (stratified)
    X_tr_df, X_tmp_df, y_tr, y_tmp = train_test_split(
        X_df, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val_df, X_te_df, y_val, y_te = train_test_split(
        X_tmp_df, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    # Fit medians on train only
    train_medians = X_tr_df.median(numeric_only=True).to_dict()
    X_tr_df = X_tr_df.fillna(train_medians)
    X_val_df = X_val_df.fillna(train_medians)
    X_te_df = X_te_df.fillna(train_medians)

    # Remove constant, duplicate, and >0.98 collinear features using train only
    kept_cols = _drop_redundant_columns(X_tr_df, CORR_THRESHOLD)

    # IDS-ML tree-based importance ranking (keep features contributing >99.5% cumulative importance, min 35)
    et_sel = ExtraTreesClassifier(
        n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=SEED
    )
    et_sel.fit(X_tr_df[kept_cols].to_numpy(dtype=np.float32), y_tr)
    imp = pd.Series(et_sel.feature_importances_, index=kept_cols).sort_values(ascending=False)
    cum = imp.cumsum()
    n_keep = max(35, int((cum <= 0.995).sum()) + 1)
    selected_cols = list(imp.index[: min(n_keep, len(kept_cols))])

    # Transform and scale on train only
    X_tr_log = _signed_log1p(X_tr_df[selected_cols].to_numpy(dtype=np.float64))
    X_val_log = _signed_log1p(X_val_df[selected_cols].to_numpy(dtype=np.float64))
    X_te_log = _signed_log1p(X_te_df[selected_cols].to_numpy(dtype=np.float64))

    scaler = StandardScaler().fit(X_tr_log)
    X_train = scaler.transform(X_tr_log).astype(np.float32)
    X_val = scaler.transform(X_val_log).astype(np.float32)
    X_test = scaler.transform(X_te_log).astype(np.float32)

    # SMOTE on training split only to boost minority attack classes without overwhelming majority
    counts = pd.Series(y_tr).value_counts().to_dict()
    target_min = 1500
    sampling_strategy = {
        cls: max(cnt, target_min) for cls, cnt in counts.items() if cnt < target_min
    }
    if sampling_strategy:
        k_neighbors = max(1, min(5, min(counts.values()) - 1))
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=SEED,
        )
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_tr)
        X_train_smote = X_train_smote.astype(np.float32)
        y_train_smote = y_train_smote.astype(np.int64)
    else:
        X_train_smote, y_train_smote = X_train, y_tr

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED_DIR / "cicids2017.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_tr,
        y_val=y_val,
        y_test=y_te,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
    )
    (PROCESSED_DIR / "feature_names.json").write_text(json.dumps(selected_cols, indent=2))
    (PROCESSED_DIR / "class_names.json").write_text(json.dumps(CLASS_NAMES, indent=2))
    meta = {
        "feature_names": selected_cols,
        "train_medians": {c: float(train_medians[c]) for c in selected_cols},
        "corr_threshold": CORR_THRESHOLD,
        "deduplicated_rows": int(len(df)),
    }
    (PROCESSED_DIR / "preprocess_meta.json").write_text(json.dumps(meta, indent=2))
    joblib.dump(scaler, PROCESSED_DIR / "scaler.pkl")

    print(f"Deduplicated rows: {len(df)}")
    print(f"Selected features: {len(selected_cols)} (from {X_df.shape[1]} raw)")
    print(f"Train: {X_train.shape} | SMOTE Train: {X_train_smote.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    print("Train class counts:", {CLASS_NAMES[k]: int(v) for k, v in sorted(counts.items())})
    sm_counts = pd.Series(y_train_smote).value_counts().to_dict()
    print("SMOTE train counts:", {CLASS_NAMES[k]: int(v) for k, v in sorted(sm_counts.items())})
    print("Saved processed data to", PROCESSED_DIR)


if __name__ == "__main__":
    main()
