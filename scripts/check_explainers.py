"""Smoke test: run every explainer on one test row and print timing and top features."""
import time

import numpy as np

from src.explain.explainers import Explainers


def main():
    E = Explainers()
    # Pick a DoS test sample
    dos_idx = E.class_names.index("DoS")
    row_id = int(np.where(E.yte == dos_idx)[0][0])
    x = E.Xte[row_id]

    print(f"Explaining test row #{row_id} (true={E.class_names[E.yte[row_id]]}):")
    for name, fn in E.M.items():
        t = time.perf_counter()
        attr = fn(x)
        ms = (time.perf_counter() - t) * 1000.0
        top = np.abs(attr).argsort()[::-1][:4]
        print(f"  {name:<15s} {ms:7.1f} ms | shape {attr.shape} | top4 {[E.names[j] for j in top]}")

    dos_attr = E.explain_specific_class(x, class_name="DoS", method="LGBM-TreeSHAP")
    top_dos = np.abs(dos_attr).argsort()[::-1][:4]
    print(f"\nSpecific DoS explanation (LGBM-TreeSHAP): {[E.names[j] for j in top_dos]}")


if __name__ == "__main__":
    main()
