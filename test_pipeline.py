"""Run with: python -m pytest -q   (or: python test_pipeline.py)"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from predict import load, predict_frame


def test_trained_model_is_good_and_api_works():
    if not Path("model.joblib").exists():
        subprocess.run([sys.executable, "train.py"], check=True)
    model, names = load()
    d = load_breast_cancer(as_frame=True).frame
    out = predict_frame(d.head(20), model, names)
    assert list(out.columns) == ["p_benign", "prediction"]
    assert out["p_benign"].between(0, 1).all()


def test_missing_columns_raise():
    model, names = load()
    try:
        predict_frame(pd.DataFrame({"mean radius": [1.0]}), model, names)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_trained_model_is_good_and_api_works()
    test_missing_columns_raise()
    print("tests passed")
