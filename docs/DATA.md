# Data & Preprocessing Notes

## Why We Upgraded from NSL-KDD to CICIDS2017

The earlier `iot-xai-ids` baseline used `NSL-KDD` (`KDDTrain+` / `KDDTest+`), which:
1. Only stored binary labels (`0 = Normal`, `1 = Attack`) in `nslkdd.npz`, making multi-class attack identification impossible.
2. Has severe train/test distribution shift and 17 unseen attack types in `KDDTest+`, capping standard supervised RF/MLP accuracy around `77% - 80%`.
3. Uses 2009-era KDD features rather than modern flow-based traffic attributes.

Following the reference framework **IDS-ML** (Li Yang & Abdallah Shami, *Software Impacts*, 2022), this project uses **`CICIDS2017_sample.csv`** from `Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning`.

## Dataset Summary (`CICIDS2017_sample.csv`)

- **Raw rows**: 56,661 network flow records, 77 raw features + `Label`.
- **Deduplicated rows**: 44,063 unique flow records (deduplicated *before* splitting to eliminate train-test leakage).
- **Split (Stratified)**: 70% Train (30,844) / 15% Validation (6,609) / 15% Test (6,610).
- **Classes (7)**: `BENIGN` (0), `DoS` (1), `PortScan` (2), `BruteForce` (3), `WebAttack` (4), `Bot` (5), `Infiltration` (6).
- **Binary Label**: `0 = BENIGN`, `1 = ATTACK` (any class > 0).

## IDS-ML Preprocessing Pipeline (`src/data/preprocess.py`)

All statistics are fitted strictly on the **training split** (zero validation/test leakage):
1. Strip whitespace, replace `+-inf` with `NaN`, impute using training medians.
2. Drop zero-variance columns (8 constant columns), exact-duplicate columns, and redundant collinear features (`|r| > 0.98`).
3. Rank remaining features via `ExtraTreesClassifier` importance and retain the top **44** features (`>99.5%` cumulative importance).
4. Apply smooth `signed_log1p(x) = sign(x) * log1p(|x|)` to handle heavy-tailed byte/rate features and `-1` flags while preserving zero baselines for Integrated Gradients, then standardize with `StandardScaler`.
5. Apply `SMOTE` on the **training split only** (raising minority classes `PortScan`, `Bot`, `BruteForce`, `Infiltration` to 1,500 samples each) for balanced multi-class learning.
