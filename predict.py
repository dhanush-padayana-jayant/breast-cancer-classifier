"""Score tumours with the saved model.

    python predict.py --demo 5            # score 5 random rows of the bundled dataset
    python predict.py --csv new.csv       # CSV with the 30 feature columns (same names as the dataset)
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


def load(path="model.joblib"):
    bundle = joblib.load(path)
    return bundle["model"], bundle["feature_names"]


def predict_frame(df, model, feature_names):
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing[:3]}{'...' if len(missing) > 3 else ''}")
    p_benign = model.predict_proba(df[feature_names].to_numpy())[:, 1]
    return pd.DataFrame({"p_benign": p_benign.round(4),
                         "prediction": np.where(p_benign >= 0.5, "benign", "malignant")},
                        index=df.index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--demo", type=int)
    ap.add_argument("--model", default="model.joblib")
    a = ap.parse_args()
    model, names = load(a.model)
    if a.csv:
        out = predict_frame(pd.read_csv(a.csv), model, names)
    else:
        d = load_breast_cancer(as_frame=True)
        rows = d.frame.sample(a.demo or 5, random_state=0)
        out = predict_frame(rows, model, names)
        out["actual"] = np.where(rows["target"] == 1, "benign", "malignant")
    print(out.to_string())
