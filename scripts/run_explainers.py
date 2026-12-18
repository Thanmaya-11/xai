"""Benchmark XAI explainers (Latency, Stability_Jaccard@10, Infidelity, Deletion_drop@10)
and compute per-attack global TreeSHAP feature importance profiles (spotlight on DoS).
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.explain.explainers import Explainers, _extract_class_shap

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "explanations"

N_SAMPLES = 120
N_STABILITY = 30
N_INFIDELITY = 50
TOP_K = 10
SIGMA = 0.05


def _topk(v, k=TOP_K):
    return set(np.argsort(-np.abs(v))[:k].tolist())


def main():
    E = Explainers()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Stratified-ish sample across test rows (preferring attack rows so deletion test has rich signal)
    attack_ids = np.where(E.yte > 0)[0]
    benign_ids = np.where(E.yte == 0)[0]
    n_atk = min(80, len(attack_ids))
    n_ben = N_SAMPLES - n_atk
    idx = np.concatenate([
        rng.choice(attack_ids, n_atk, replace=False),
        rng.choice(benign_ids, n_ben, replace=False),
    ])
    rng.shuffle(idx)
    np.save(OUT_DIR / "sample_idx.npy", idx)

    A = {}
    timings_ms = {}
    print("Computing attributions on", len(idx), "test samples...")
    for name, fn in E.M.items():
        fn(E.Xte[idx[0]])  # warm-up
        t0 = time.perf_counter()
        attrs = np.array([fn(E.Xte[i]) for i in idx])
        timings_ms[name] = (time.perf_counter() - t0) / len(idx) * 1000.0
        A[name] = attrs
        np.save(OUT_DIR / f"{name}.npy", attrs)
        top3 = np.abs(attrs).mean(axis=0).argsort()[::-1][:3]
        print(f"  {name:<15s} {timings_ms[name]:6.1f} ms/row | top3={[E.names[j] for j in top3]}")

    (OUT_DIR / "timings_ms.json").write_text(json.dumps(timings_ms, indent=2))

    # 1) Stability (Jaccard@10 under Gaussian perturbation)
    stability = {k: [] for k in E.M}
    for j in range(N_STABILITY):
        x = E.Xte[idx[j]]
        xp = x + rng.normal(0.0, SIGMA, size=x.shape).astype(x.dtype)
        for name, fn in E.M.items():
            a = _topk(A[name][j])
            b = _topk(fn(xp))
            stability[name].append(len(a & b) / max(len(a | b), 1))

    # 2) Optimally scaled Infidelity (lower = better)
    all_attrs = {
        **A,
        "LGBM-Random": rng.normal(size=A["LGBM-TreeSHAP"].shape),
        "MLP-Random": rng.normal(size=A["MLP-IG"].shape),
    }
    infidelity = {k: [] for k in all_attrs}
    for j in range(N_INFIDELITY):
        x = E.Xte[idx[j]]
        pert = rng.normal(0.0, SIGMA, size=(50, len(x))).astype(x.dtype)
        dF = {mk: E.F[mk](x[None]) - E.F[mk](x - pert) for mk in E.F}
        for name, attrs in all_attrs.items():
            mk = name.split("-")[0]
            s = pert @ attrs[j]
            df = dF[mk]
            beta = (s @ df) / (s @ s + 1e-12)
            infidelity[name].append(float(np.mean((beta * s - df) ** 2)))

    # 3) Deletion drop@10 (set top-10 features to baseline 0 = standardized mean)
    def _deletion_drop(mk, vecs, row_ids):
        X = E.Xte[row_ids]
        X_masked = X.copy()
        for r, v in enumerate(vecs):
            X_masked[r, list(_topk(v, TOP_K))] = 0.0
        return float((E.F[mk](X) - E.F[mk](X_masked)).mean())

    deletion = {}
    for name in E.M:
        mk = name.split("-")[0]
        sel = np.where(E.F[mk](E.Xte[idx]) > 0.5)[0]
        deletion[name] = _deletion_drop(mk, A[name][sel], idx[sel]) if len(sel) else 0.0
    for mk in ("LGBM", "MLP"):
        sel = np.where(E.F[mk](E.Xte[idx]) > 0.5)[0]
        deletion[f"{mk}-Random"] = float(
            np.mean([
                _deletion_drop(mk, rng.normal(size=(len(sel), E.Xte.shape[1])), idx[sel])
                for _ in range(15)
            ])
        )

    df_metrics = pd.DataFrame(
        {
            "Latency_ms": timings_ms,
            "Stability_Jaccard@10": {k: float(np.mean(v)) for k, v in stability.items()},
            "Infidelity": {k: float(np.mean(v)) for k, v in infidelity.items()},
            "Deletion_drop@10": deletion,
        }
    )
    df_metrics.to_csv(RESULTS_DIR / "xai_metrics.csv")
    print("\n=== XAI Benchmark Metrics ===")
    print(df_metrics.round(4).to_string())

    # 4) Global per-attack TreeSHAP feature importance profiles (using LGBM-TreeSHAP)
    per_attack_profiles = {}
    for c_idx, cname in enumerate(E.class_names):
        if cname == "BENIGN":
            continue
        cls_rows = np.where(E.yte == c_idx)[0]
        if len(cls_rows) == 0:
            continue
        take = cls_rows[: min(150, len(cls_rows))]
        sv = E._tree_lgbm.shap_values(E.Xte[take])
        cls_sv = _extract_class_shap(sv, class_idx=c_idx)
        mean_abs = np.abs(cls_sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:10]
        per_attack_profiles[cname] = [
            {"feature": E.names[j], "mean_abs_shap": round(float(mean_abs[j]), 5)}
            for j in order
        ]

    (RESULTS_DIR / "per_attack_top_features.json").write_text(
        json.dumps(per_attack_profiles, indent=2)
    )

    # Focused DoS XAI feature importance bar plot
    if "DoS" in per_attack_profiles:
        dos_top = per_attack_profiles["DoS"][:10][::-1]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(
            [d["feature"] for d in dos_top],
            [d["mean_abs_shap"] for d in dos_top],
            color="#2563eb",
        )
        ax.set_xlabel("Mean |TreeSHAP value| for DoS Class")
        ax.set_title("Top 10 Features Driving DoS Attack Detection (LGBM-TreeSHAP)")
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / "dos_feature_importance.png", dpi=160)
        plt.close(fig)

    print("\nSaved per-attack XAI profiles to", RESULTS_DIR / "per_attack_top_features.json")


if __name__ == "__main__":
    main()
