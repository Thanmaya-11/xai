"""Interactive Streamlit dashboard for XAI-IDS (binary + multi-class + DoS spotlight)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data.loader import load_processed
from src.explain.explainers import Explainers
from src.models.mlp import load_model as load_mlp
from src.models.predict import classify, load_thresholds

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models_saved"

st.set_page_config(page_title="XAI-IDS (IDS-ML Framework)", layout="wide")


@st.cache_resource
def _load_bundle():
    data = load_processed()
    lccde = joblib.load(MODELS_DIR / "lccde.pkl")
    mlp = load_mlp(MODELS_DIR / "mlp.pt")
    thresholds = load_thresholds()
    explainers = Explainers()
    return data, lccde, mlp, thresholds, explainers


def main():
    st.title("Explainable Intrusion Detection System (IDS-ML + XAI)")
    st.caption(
        "Multi-class attack classification + calibrated threshold detection + "
        "SHAP / LIME / Integrated Gradients explanations on CICIDS2017."
    )

    data, lccde, mlp, thresholds, E = _load_bundle()
    Xte, yte = data["X_test"], data["y_test"]
    class_names = data["class_names"]
    feat_names = data["feature_names"]

    tab1, tab2, tab3 = st.tabs(["Model Accuracy", "Live Flow Inspector & XAI", "XAI Benchmark & Attack Profiles"])

    with tab1:
        comp_path = RESULTS_DIR / "model_comparison.csv"
        if comp_path.exists():
            st.subheader("Test Set Performance (Binary + Multi-Class + Focused DoS)")
            df_comp = pd.read_csv(comp_path, index_col=0)
            st.dataframe(df_comp.style.format("{:.4f}"), use_container_width=True)
        cm_path = RESULTS_DIR / "confusion_matrix_lccde.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="LCCDE Multi-Class Confusion Matrix", width=650)

    with tab2:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            selected_cls = st.selectbox("Filter test rows by true class", class_names, index=1)
        cls_idx = class_names.index(selected_cls)
        matching_ids = np.where(yte == cls_idx)[0]
        with col_b:
            pos = st.slider("Sample index within class", 0, max(len(matching_ids) - 1, 0), 0)
        row_id = int(matching_ids[pos])
        with col_c:
            xai_method = st.selectbox(
                "XAI Method",
                ["LGBM-TreeSHAP", "RF-TreeSHAP", "LCCDE-LIME", "MLP-IG"],
                index=0,
            )

        x = Xte[row_id : row_id + 1]
        res_lccde = classify(lccde, x, class_names, thresholds["LCCDE"], use_lccde_rule=True)
        res_mlp = classify(mlp, x, class_names, thresholds["MLP"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("True Class", selected_cls)
        m2.metric("LCCDE Prediction", res_lccde["attack_class"][0], f"P(Attack)={res_lccde['attack_probability'][0]:.3f}")
        m3.metric("MLP Prediction", res_mlp["attack_class"][0], f"P(Attack)={res_mlp['attack_probability'][0]:.3f}")
        m4.metric("DoS Focused Alert", "ALERT" if res_lccde["dos_alert"][0] else "Clear", f"P(DoS)={res_lccde['dos_probability'][0]:.3f}")

        target_explain = res_lccde["attack_class"][0]
        attr = E.explain_specific_class(Xte[row_id], class_name=target_explain, method=xai_method)
        top_idx = np.argsort(np.abs(attr))[::-1][:10][::-1]

        fig, ax = plt.subplots(figsize=(8, 4.2))
        colors = ["#dc2626" if attr[j] > 0 else "#2563eb" for j in top_idx]
        ax.barh([feat_names[j] for j in top_idx], [attr[j] for j in top_idx], color=colors)
        ax.set_xlabel("Feature Attribution")
        ax.set_title(f"{xai_method} Explanation for Predicted Class: {target_explain} (Row #{row_id})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        xai_path = RESULTS_DIR / "xai_metrics.csv"
        if xai_path.exists():
            st.subheader("XAI Faithfulness, Stability & Latency Benchmark")
            st.dataframe(pd.read_csv(xai_path, index_col=0).style.format("{:.4f}"), use_container_width=True)
        prof_path = RESULTS_DIR / "per_attack_top_features.json"
        if prof_path.exists():
            st.subheader("Top Driving Features by Attack Type (LGBM-TreeSHAP)")
            profiles = json.loads(prof_path.read_text())
            atk_pick = st.selectbox("Attack Type", list(profiles.keys()))
            st.table(pd.DataFrame(profiles[atk_pick]))


if __name__ == "__main__":
    main()
