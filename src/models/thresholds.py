"""Validation-calibrated threshold tuning for binary, multi-class, and focused attack detection."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def tune_binary_threshold(y_val_bin, p_val_attack):
    """Find probability threshold t in [0.05, 0.95] maximizing binary F1 (tie-break balanced acc)."""
    best_t, best_score, best_f1 = 0.5, -1.0, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (p_val_attack >= t).astype(int)
        f1 = f1_score(y_val_bin, preds, zero_division=0)
        bal = balanced_accuracy_score(y_val_bin, preds)
        score = 0.7 * f1 + 0.3 * bal
        if score > best_score:
            best_score = score
            best_t = float(t)
            best_f1 = float(f1)
    return {"threshold": round(best_t, 4), "val_f1": round(best_f1, 4)}


def tune_focused_attack_threshold(y_val_multi, p_val_multi, attack_idx):
    """Tune One-vs-Rest threshold for a focused attack class (e.g., DoS)."""
    y_true = (y_val_multi == attack_idx).astype(int)
    p_cls = p_val_multi[:, attack_idx]
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (p_cls >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return {"threshold": round(best_t, 4), "val_f1": round(best_f1, 4)}


def tune_multiclass_multipliers(y_val_multi, p_val_multi, n_rounds=3):
    """Coordinate-ascent search over per-class probability multipliers on validation data.

    Adjusting class multipliers boosts recall/precision on rare attack classes (e.g.,
    Infiltration, Bot, WebAttack) without sacrificing majority-class accuracy.
    """
    n_classes = p_val_multi.shape[1]
    mult = np.ones(n_classes, dtype=np.float64)

    def _objective(m):
        preds = np.argmax(p_val_multi * m[None, :], axis=1)
        acc = (preds == y_val_multi).mean()
        macro_f1 = f1_score(y_val_multi, preds, average="macro", zero_division=0)
        return 0.5 * acc + 0.5 * macro_f1

    best_obj = _objective(mult)
    grid = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
    for _ in range(n_rounds):
        improved = False
        for c in range(n_classes):
            orig = mult[c]
            best_c = orig
            for g in grid:
                mult[c] = g
                obj = _objective(mult)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_c = g
                    improved = True
            mult[c] = best_c
        if not improved:
            break
    return [round(float(x), 4) for x in mult]


def apply_multiclass_multipliers(proba, multipliers):
    """Predict multi-class labels using calibrated per-class multipliers."""
    m = np.asarray(multipliers, dtype=np.float64)
    return np.argmax(np.asarray(proba) * m[None, :], axis=1)
