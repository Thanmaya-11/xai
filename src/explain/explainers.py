"""Unified XAI wrapper supporting TreeSHAP, KernelSHAP, LIME, and Integrated Gradients
for both binary (Attack vs Benign) and specific attack-class explanations (e.g. DoS).
"""
import os
from pathlib import Path

import joblib
import numpy as np
import shap
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from lime.lime_tabular import LimeTabularExplainer

from src.data.loader import load_processed
from src.models.mlp import load_model as load_mlp

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models_saved"


class _AttackLogitWrapper(nn.Module):
    """Differentiable wrapper computing log(P(Attack) / P(BENIGN)) from multi-class logits."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x):
        logits = self.mlp(x)
        attack_lse = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
        benign_logit = logits[:, 0:1]
        return attack_lse - benign_logit


def _extract_class_shap(sv, class_idx=None):
    """Extract (N, F) SHAP matrix for a specific class or Attack-vs-Benign (-class_0)."""
    if isinstance(sv, list):
        arr = np.stack(sv, axis=-1)  # (N, F, C)
    else:
        arr = np.asarray(sv)
    if arr.ndim == 2:
        return arr
    if class_idx is None:
        # In probability space sum_c sv[..., c] == 0, so -sv[..., 0] equals sum_{c>0} sv[..., c]
        return -arr[..., 0]
    return arr[..., class_idx]


class Explainers:
    """Holds processed data, trained models, and XAI explainers."""

    def __init__(self, bg_samples=50):
        data = load_processed()
        self.Xtr = data["X_train"]
        self.Xval = data["X_val"]
        self.Xte = data["X_test"]
        self.ytr = data["y_train"]
        self.yval = data["y_val"]
        self.yte = data["y_test"]
        self.yte_bin = data["y_test_bin"]
        self.names = data["feature_names"]
        self.class_names = data["class_names"]

        self.rf = joblib.load(MODELS_DIR / "rf.pkl")
        self.xgb = joblib.load(MODELS_DIR / "xgb.pkl")
        self.lgbm = joblib.load(MODELS_DIR / "lgbm.pkl")
        self.lccde = joblib.load(MODELS_DIR / "lccde.pkl")
        self.mlp = load_mlp(MODELS_DIR / "mlp.pt")
        self.mlp_attack_net = _AttackLogitWrapper(self.mlp).eval()

        # Probability functions P(Attack) = 1 - P(BENIGN) for faithfulness/deletion tests
        self.F = {
            "RF": lambda X: 1.0 - self.rf.predict_proba(X)[:, 0],
            "XGB": lambda X: 1.0 - self.xgb.predict_proba(X)[:, 0],
            "LGBM": lambda X: 1.0 - self.lgbm.predict_proba(X)[:, 0],
            "LCCDE": lambda X: 1.0 - self.lccde.predict_proba(X)[:, 0],
            "MLP": lambda X: self.mlp.predict_attack_proba(X),
        }

        self._tree_rf = shap.TreeExplainer(self.rf)
        self._tree_lgbm = shap.TreeExplainer(self.lgbm)
        bg = shap.kmeans(self.Xtr, bg_samples)
        self._kern_mlp = shap.KernelExplainer(
            lambda X: self.mlp.predict_attack_proba(X), bg
        )
        self._lime = LimeTabularExplainer(
            self.Xtr,
            feature_names=self.names,
            class_names=self.class_names,
            discretize_continuous=False,
            sample_around_instance=True,
            mode="classification",
            random_state=42,
        )
        self._ig_attack = IntegratedGradients(self.mlp_attack_net)
        self._ig_multi = IntegratedGradients(self.mlp)

        # Standard attack-vs-benign attribution callables: x (1D) -> attribution (1D)
        self.M = {
            "RF-TreeSHAP": lambda x: _extract_class_shap(
                self._tree_rf.shap_values(x[None]), class_idx=None
            )[0],
            "LGBM-TreeSHAP": lambda x: _extract_class_shap(
                self._tree_lgbm.shap_values(x[None]), class_idx=None
            )[0],
            "LCCDE-LIME": self._lime_attack_fn(self.lccde.predict_proba),
            "MLP-KernelSHAP": lambda x: np.asarray(
                self._kern_mlp.shap_values(x[None], nsamples=400, silent=True)
            ).reshape(-1),
            "MLP-LIME": self._lime_attack_fn(self.mlp.predict_proba),
            "MLP-IG": lambda x: self._ig_attack.attribute(
                torch.tensor(x[None], dtype=torch.float32), n_steps=50
            )
            .detach()
            .numpy()[0],
        }

    def _lime_attack_fn(self, proba_fn):
        """Explain Attack (= 1 - BENIGN) via LIME binary projection of multi-class probabilities."""
        def binary_proba(X):
            p = proba_fn(X)
            p_benign = p[:, 0:1]
            p_attack = 1.0 - p_benign
            return np.hstack([p_benign, p_attack])

        lime_bin = LimeTabularExplainer(
            self.Xtr,
            feature_names=self.names,
            class_names=["BENIGN", "ATTACK"],
            discretize_continuous=False,
            sample_around_instance=True,
            mode="classification",
            random_state=42,
        )

        def explain(x):
            e = lime_bin.explain_instance(
                x, binary_proba, num_features=12, num_samples=800, labels=(1,)
            )
            v = np.zeros(len(x), dtype=np.float64)
            for idx, weight in e.as_map()[1]:
                v[idx] = weight
            return v

        return explain

    def explain_specific_class(self, x, class_name="DoS", method="RF-TreeSHAP"):
        """Return attribution vector explaining why row x resembles `class_name` (e.g. DoS)."""
        cls_idx = self.class_names.index(class_name)
        if method == "RF-TreeSHAP":
            sv = self._tree_rf.shap_values(x[None])
            return _extract_class_shap(sv, class_idx=cls_idx)[0]
        if method == "LGBM-TreeSHAP":
            sv = self._tree_lgbm.shap_values(x[None])
            return _extract_class_shap(sv, class_idx=cls_idx)[0]
        if method == "MLP-IG":
            return (
                self._ig_multi.attribute(
                    torch.tensor(x[None], dtype=torch.float32),
                    target=cls_idx,
                    n_steps=50,
                )
                .detach()
                .numpy()[0]
            )
        if method == "LCCDE-LIME":
            e = self._lime.explain_instance(
                x,
                self.lccde.predict_proba,
                num_features=12,
                num_samples=800,
                labels=(cls_idx,),
            )
            v = np.zeros(len(x), dtype=np.float64)
            for idx, weight in e.as_map()[cls_idx]:
                v[idx] = weight
            return v
        raise ValueError(f"Unsupported method for multi-class explanation: {method}")
