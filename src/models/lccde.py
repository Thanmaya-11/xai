"""Leader Class and Confidence Decision Ensemble (LCCDE) from IDS-ML.

Reference:
    L. Yang and A. Shami, "A Transfer Learning and Optimized CNN Based Intrusion Detection
    System for Internet of Vehicles" / "IDS-ML: An open source code for Intrusion Detection
    System development using Machine Learning" (Software Impacts, 2022).
"""
import numpy as np
from sklearn.metrics import f1_score


class LCCDEEnsemble:
    """Combines multiple trained classifiers by assigning a per-class Leader via validation F1
    and resolving disagreements using Leader priority + prediction confidence.
    """

    def __init__(self, models: dict, class_names: list):
        """
        Args:
            models: mapping {model_name: fitted_sklearn_like_estimator}
            class_names: ordered list of class names (index 0 == BENIGN)
        """
        self.models = models
        self.model_names = list(models.keys())
        self.class_names = list(class_names)
        self.n_classes = len(class_names)
        self.leaders = {}          # class_idx -> best model_name
        self.val_f1_matrix = {}    # model_name -> array of shape (n_classes,)
        self.model_weights = {}    # model_name -> macro F1 weight for calibrated predict_proba

    def fit_leaders(self, X_val, y_val):
        """Identify the best-performing Leader model for each attack class on validation data."""
        for name, model in self.models.items():
            preds = model.predict(X_val)
            f1s = f1_score(
                y_val, preds, labels=list(range(self.n_classes)), average=None, zero_division=0
            )
            self.val_f1_matrix[name] = f1s
            self.model_weights[name] = float(np.mean(f1s))

        for c in range(self.n_classes):
            best_name = max(self.model_names, key=lambda m: self.val_f1_matrix[m][c])
            self.leaders[c] = best_name

        # Normalize soft-voting weights
        total_w = sum(self.model_weights.values()) or 1.0
        for name in self.model_names:
            self.model_weights[name] /= total_w
        return self

    def predict_proba(self, X):
        """Compute leader-informed confidence-weighted probabilities across base models."""
        X_arr = np.asarray(X)
        probs_by_model = {m: self.models[m].predict_proba(X_arr) for m in self.model_names}
        # Base weighted average plus extra weight on each class's designated Leader probability
        avg_prob = np.zeros((len(X_arr), self.n_classes), dtype=np.float64)
        for m in self.model_names:
            avg_prob += self.model_weights[m] * probs_by_model[m]

        leader_prob = np.zeros_like(avg_prob)
        for c in range(self.n_classes):
            leader_name = self.leaders[c]
            leader_prob[:, c] = probs_by_model[leader_name][:, c]

        combined = 0.5 * avg_prob + 0.5 * leader_prob
        row_sums = combined.sum(axis=1, keepdims=True)
        return (combined / np.maximum(row_sums, 1e-12)).astype(np.float64)

    def predict(self, X):
        """LCCDE decision rule: agreement -> leader match + confidence -> max confidence."""
        X_arr = np.asarray(X)
        n = len(X_arr)
        probs = {m: self.models[m].predict_proba(X_arr) for m in self.model_names}
        preds = {m: np.argmax(probs[m], axis=1) for m in self.model_names}
        confs = {m: np.max(probs[m], axis=1) for m in self.model_names}

        out = np.empty(n, dtype=np.int64)
        for i in range(n):
            row_preds = [preds[m][i] for m in self.model_names]
            # Case 1: unanimous agreement
            if len(set(row_preds)) == 1:
                out[i] = row_preds[0]
                continue

            # Case 2: check which models predict a class for which they are the Leader
            leader_candidates = []
            for m in self.model_names:
                c = int(preds[m][i])
                if self.leaders[c] == m:
                    leader_candidates.append((confs[m][i], c))

            if leader_candidates:
                # Pick leader-backed class with highest confidence
                out[i] = max(leader_candidates, key=lambda pair: pair[0])[1]
            else:
                # Fallback: pick overall highest-confidence prediction
                best_m = max(self.model_names, key=lambda m: confs[m][i])
                out[i] = preds[best_m][i]
        return out

    def leader_summary(self):
        """Return a readable {class_name: (leader_model, val_f1)} summary."""
        return {
            self.class_names[c]: (
                self.leaders[c],
                float(self.val_f1_matrix[self.leaders[c]][c]),
            )
            for c in range(self.n_classes)
        }
