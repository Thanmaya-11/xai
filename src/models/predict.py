"""Predict binary intrusion, multi-class attack type, focused DoS alert, and top-K XAI reasons.

Run from the repo root:
    python -m src.models.predict
"""
import json
from pathlib import Path

import joblib
import numpy as np

from src.data.loader import load_processed, transform_raw_features
from src.models.mlp import load_model as load_mlp
from src.models.thresholds import apply_multiclass_multipliers

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models_saved"


def load_thresholds(path=MODELS_DIR / "thresholds.json"):
    return json.loads(Path(path).read_text())


def classify(model, X, class_names, threshold_cfg, use_lccde_rule=False):
    """Classify scaled rows into binary, multi-class attack label, and focused DoS alert."""
    proba = model.predict_proba(X)
    p_attack = 1.0 - proba[:, 0]
    t_bin = threshold_cfg["binary_threshold"]
    t_dos = threshold_cfg["dos_threshold"]
    mult = threshold_cfg["multiclass_multipliers"]

    bin_labels = np.where(p_attack >= t_bin, "ATTACK", "BENIGN")
    if use_lccde_rule and not threshold_cfg.get("use_calibrated_multi", True):
        multi_idx = model.predict(X)
    else:
        multi_idx = apply_multiclass_multipliers(proba, mult)
    attack_labels = np.array([class_names[int(i)] for i in multi_idx])

    dos_idx = class_names.index("DoS")
    dos_proba = proba[:, dos_idx]
    dos_alert = dos_proba >= t_dos

    return {
        "binary_label": bin_labels,
        "attack_probability": p_attack,
        "attack_class": attack_labels,
        "class_probabilities": proba,
        "dos_probability": dos_proba,
        "dos_alert": dos_alert,
    }


def preprocess_raw(df_raw):
    """Transform raw CICIDS2017 feature rows into scaled model inputs."""
    return transform_raw_features(df_raw)


if __name__ == "__main__":
    data = load_processed()
    X_test, y_test = data["X_test"], data["y_test"]
    y_test_bin = data["y_test_bin"]
    class_names = data["class_names"]
    thresholds = load_thresholds()

    lccde = joblib.load(MODELS_DIR / "lccde.pkl")
    mlp = load_mlp()

    res_lccde = classify(lccde, X_test, class_names, thresholds["LCCDE"], use_lccde_rule=True)
    res_mlp = classify(mlp, X_test, class_names, thresholds["MLP"])

    print("Sample test predictions (LCCDE | Calibrated Thresholds):")
    rng = np.random.default_rng(7)
    # Show mix across classes
    sample_ids = []
    for c in range(len(class_names)):
        hits = np.where(y_test == c)[0]
        if len(hits):
            sample_ids.extend(hits[:2].tolist())

    for i in sample_ids:
        pred_cls = res_lccde["attack_class"][i]
        true_cls = class_names[int(y_test[i])]
        p_atk = res_lccde["attack_probability"][i]
        p_dos = res_lccde["dos_probability"][i]
        print(
            f"  row #{i:4d}: {res_lccde['binary_label'][i]:6s} -> {pred_cls:12s} "
            f"(P_atk={p_atk:.3f}, P_DoS={p_dos:.3f}) | true: {true_cls}"
        )

    lccde_bin_acc = ((res_lccde["binary_label"] == "ATTACK").astype(int) == y_test_bin).mean()
    lccde_multi_acc = (res_lccde["attack_class"] == np.array([class_names[i] for i in y_test])).mean()
    mlp_bin_acc = ((res_mlp["binary_label"] == "ATTACK").astype(int) == y_test_bin).mean()
    mlp_multi_acc = (res_mlp["attack_class"] == np.array([class_names[i] for i in y_test])).mean()
    print(f"\nLCCDE -> Binary Acc: {lccde_bin_acc:.4f} | Multi-Class Acc: {lccde_multi_acc:.4f}")
    print(f"MLP   -> Binary Acc: {mlp_bin_acc:.4f} | Multi-Class Acc: {mlp_multi_acc:.4f}")
