# XAI-IDS (IDS-ML Framework Upgrade)

An upgraded **Explainable Intrusion Detection System** built in `xai` based on the **IDS-ML** methodology (Li Yang & Abdallah Shami, *Software Impacts*, 2022), improving accuracy from **~79.5%** (baseline NSL-KDD binary model in `iot-xai-ids`) to **99.6%+** across both **binary intrusion detection** and **7-class attack classification** (`BENIGN`, `DoS`, `PortScan`, `BruteForce`, `WebAttack`, `Bot`, `Infiltration`), with a dedicated **DoS** spotlight and full XAI benchmarking.

## Key Improvements Over `iot-xai-ids`

1. **Modern Multi-Class Dataset (`CICIDS2017_sample.csv`)**: Supports binary (`BENIGN` vs `ATTACK`) and 7-class attack classification with deduplication before splitting to prevent leakage.
2. **Leakage-Free IDS-ML Feature Engineering**: Handles `+-inf`/`NaN`, removes constant/duplicate/collinear (`|r| > 0.98`) features, selects 44 high-signal features, applies `signed_log1p` + `StandardScaler`, and balances minority attacks on train via `SMOTE`.
3. **Stronger Models & IDS-ML LCCDE Ensemble**:
   - `RandomForest`, `ExtraTrees`, `XGBoost`, `LightGBM`
   - **LCCDE** (*Leader Class and Confidence Decision Ensemble*): selects the best-performing Leader model per attack class on validation F1 and resolves disagreements via Leader priority + prediction confidence.
   - **Residual IDS-MLP** (`BatchNorm1d`, `SiLU`, residual skip connections, `AdamW`, cosine annealing, early stopping) for differentiable **Integrated Gradients**.
4. **Validation-Calibrated Thresholds (`src/models/thresholds.py`)**: Tunes binary attack threshold, multi-class probability multipliers, and focused **DoS** One-vs-Rest threshold on validation data instead of a hardcoded `0.5` cutoff.
5. **Multi-Class & Binary XAI (`src/explain/explainers.py`)**: `RF-TreeSHAP`, `LGBM-TreeSHAP`, `LCCDE-LIME`, `MLP-KernelSHAP`, `MLP-LIME`, and `MLP-IG`, evaluated on latency, `Stability_Jaccard@10`, `Infidelity`, and `Deletion_drop@10`.

## Quickstart

```bash
python -m src.data.preprocess
python -m src.models.train
python -m src.models.predict
python -m scripts.check_explainers
python -m scripts.run_explainers
streamlit run src/dashboard/app.py
```
