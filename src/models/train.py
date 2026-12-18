"""Train IDS-ML tree ensembles (RF, ET, XGB, LGBM, LCCDE) and Residual MLP,
calibrate decision thresholds on validation, and evaluate binary + multi-class performance.
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.data.loader import load_processed
from src.models.lccde import LCCDEEnsemble
from src.models.mlp import save_model as save_mlp, train_mlp
from src.models.thresholds import (
    apply_multiclass_multipliers,
    tune_binary_threshold,
    tune_focused_attack_threshold,
    tune_multiclass_multipliers,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
SAVE_DIR = ROOT / "models_saved"
RESULTS_DIR = ROOT / "results"
SEED = 42


def _binary_metrics(y_true_bin, p_attack, threshold):
    preds = (p_attack >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, preds, labels=[0, 1]).ravel()
    far = fp / max(fp + tn, 1)
    return {
        "bin_acc": accuracy_score(y_true_bin, preds),
        "bin_f1": f1_score(y_true_bin, preds, zero_division=0),
        "bin_prec": precision_score(y_true_bin, preds, zero_division=0),
        "bin_rec": recall_score(y_true_bin, preds, zero_division=0),
        "bin_auc": roc_auc_score(y_true_bin, p_attack),
        "false_alarm_rate": far,
    }


def _dos_metrics(y_true_multi, proba, dos_idx, threshold):
    y_dos = (y_true_multi == dos_idx).astype(int)
    p_dos = proba[:, dos_idx]
    preds = (p_dos >= threshold).astype(int)
    return {
        "dos_acc": accuracy_score(y_dos, preds),
        "dos_f1": f1_score(y_dos, preds, zero_division=0),
        "dos_prec": precision_score(y_dos, preds, zero_division=0),
        "dos_rec": recall_score(y_dos, preds, zero_division=0),
    }


def _save_confusion_matrix(y_true, y_pred, class_names, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    data = load_processed()
    Xtr, Xval, Xte = data["X_train"], data["X_val"], data["X_test"]
    ytr, yval, yte = data["y_train"], data["y_val"], data["y_test"]
    yval_bin, yte_bin = data["y_val_bin"], data["y_test_bin"]
    Xtr_sm, ytr_sm = data["X_train_smote"], data["y_train_smote"]
    class_names = data["class_names"]
    n_classes = len(class_names)
    dos_idx = class_names.index("DoS")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    ).fit(Xtr_sm, ytr_sm)
    joblib.dump(rf, SAVE_DIR / "rf.pkl")

    print("2/6 Training Extra Trees...")
    et = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    ).fit(Xtr_sm, ytr_sm)
    joblib.dump(et, SAVE_DIR / "et.pkl")

    print("3/6 Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    ).fit(Xtr_sm, ytr_sm)
    joblib.dump(xgb, SAVE_DIR / "xgb.pkl")

    print("4/6 Training LightGBM...")
    lgbm = LGBMClassifier(
        n_estimators=350,
        num_leaves=63,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multiclass",
        num_class=n_classes,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    ).fit(Xtr_sm, ytr_sm)
    joblib.dump(lgbm, SAVE_DIR / "lgbm.pkl")

    print("5/6 Building IDS-ML LCCDE Ensemble (selecting per-class leaders on val)...")
    base_models = {"RF": rf, "ET": et, "XGB": xgb, "LGBM": lgbm}
    lccde = LCCDEEnsemble(base_models, class_names).fit_leaders(Xval, yval)
    joblib.dump(lccde, SAVE_DIR / "lccde.pkl")
    print("  LCCDE class leaders:", lccde.leader_summary())

    print("6/6 Training Residual IDS-MLP...")
    mlp = train_mlp(Xtr_sm, ytr_sm, Xval, yval, epochs=45, batch_size=256, lr=2e-3, seed=SEED)
    save_mlp(mlp, SAVE_DIR / "mlp.pt")

    # Validation-calibrated threshold optimization
    all_models = {**base_models, "LCCDE": lccde, "MLP": mlp}
    thresholds = {}
    rows = []
    report_lines = []

    for name, model in all_models.items():
        p_val = model.predict_proba(Xval)
        p_te = model.predict_proba(Xte)

        bin_cfg = tune_binary_threshold(yval_bin, 1.0 - p_val[:, 0])
        dos_cfg = tune_focused_attack_threshold(yval, p_val, dos_idx)
        mult_w = tune_multiclass_multipliers(yval, p_val)
        thresholds[name] = {
            "binary_threshold": bin_cfg["threshold"],
            "dos_threshold": dos_cfg["threshold"],
            "multiclass_multipliers": mult_w,
        }

        if name == "LCCDE":
            # Compare raw LCCDE rule vs calibrated multipliers on validation; pick best on val
            raw_val_pred = lccde.predict(Xval)
            cal_val_pred = apply_multiclass_multipliers(p_val, mult_w)
            raw_score = 0.5 * accuracy_score(yval, raw_val_pred) + 0.5 * f1_score(
                yval, raw_val_pred, average="macro", zero_division=0
            )
            cal_score = 0.5 * accuracy_score(yval, cal_val_pred) + 0.5 * f1_score(
                yval, cal_val_pred, average="macro", zero_division=0
            )
            use_cal = cal_score > raw_score
            thresholds[name]["use_calibrated_multi"] = bool(use_cal)
            y_pred_multi = (
                apply_multiclass_multipliers(p_te, mult_w) if use_cal else lccde.predict(Xte)
            )
        else:
            y_pred_multi = apply_multiclass_multipliers(p_te, mult_w)

        multi_acc = accuracy_score(yte, y_pred_multi)
        multi_macro_f1 = f1_score(yte, y_pred_multi, average="macro", zero_division=0)
        multi_weighted_f1 = f1_score(yte, y_pred_multi, average="weighted", zero_division=0)
        b_met = _binary_metrics(yte_bin, 1.0 - p_te[:, 0], bin_cfg["threshold"])
        d_met = _dos_metrics(yte, p_te, dos_idx, dos_cfg["threshold"])

        rows.append(
            {
                "Model": name,
                "Multi_Acc": multi_acc,
                "Multi_Macro_F1": multi_macro_f1,
                "Multi_Weighted_F1": multi_weighted_f1,
                "Binary_Acc": b_met["bin_acc"],
                "Binary_F1": b_met["bin_f1"],
                "Binary_ROC_AUC": b_met["bin_auc"],
                "FAR": b_met["false_alarm_rate"],
                "DoS_Acc": d_met["dos_acc"],
                "DoS_F1": d_met["dos_f1"],
                "Bin_Thresh": bin_cfg["threshold"],
                "DoS_Thresh": dos_cfg["threshold"],
            }
        )

        cls_rep = classification_report(
            yte, y_pred_multi, target_names=class_names, digits=4, zero_division=0
        )
        report_lines.append(f"=== {name} ===\n{cls_rep}")

        if name in ("LCCDE", "MLP", "XGB"):
            _save_confusion_matrix(
                yte,
                y_pred_multi,
                class_names,
                f"{name} Multi-Class Confusion Matrix (Acc={multi_acc:.4f})",
                RESULTS_DIR / f"confusion_matrix_{name.lower()}.png",
            )

    (SAVE_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    df_res = pd.DataFrame(rows).set_index("Model")
    df_res.to_csv(RESULTS_DIR / "model_comparison.csv")
    (RESULTS_DIR / "classification_report.txt").write_text("\n".join(report_lines))

    print("\n=== Test Set Model Comparison ===")
    print(df_res.round(4).to_string())
    print("\nSaved models to", SAVE_DIR)
    print("Saved evaluation artifacts to", RESULTS_DIR)


if __name__ == "__main__":
    main()
