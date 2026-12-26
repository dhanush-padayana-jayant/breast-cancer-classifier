"""Breast-cancer tumour classifier: compare models with cross-validation, tune the best,
evaluate once on a held-out test set, and save the model and report figures.

Data: the Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn
(569 samples, 30 numeric features, malignant vs benign).

Usage:
    python train.py                 # writes results/ and model.joblib
    python train.py --seed 7 --test_size 0.25
"""
import argparse
import warnings
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibrationDisplay
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


warnings.filterwarnings("ignore", category=FutureWarning)


def build_candidates(seed):
    """Every model sits in a pipeline, so scaling is fitted inside each CV fold (no leakage)."""
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        "random_forest": make_pipeline(RandomForestClassifier(n_estimators=300, random_state=seed)),
    }


PARAM_GRIDS = {
    "logistic_regression": {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
    "svm_rbf": {"svc__C": [0.5, 1, 5, 20], "svc__gamma": ["scale", 0.01, 0.003]},
    "random_forest": {"randomforestclassifier__max_depth": [None, 4, 8],
                      "randomforestclassifier__min_samples_leaf": [1, 3]},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    data = load_breast_cancer()
    X, y, names = data.data, data.target, data.feature_names
    # target: 0 = malignant, 1 = benign
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size, stratify=y,
                                              random_state=args.seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)

    # 1) compare models with 5-fold CV on the training split only
    cv_scores = {}
    for name, model in build_candidates(args.seed).items():
        s = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
        cv_scores[name] = {"mean_auc": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
        print(f"{name:20s} CV AUC = {s.mean():.4f} +/- {s.std():.4f}")
    best_name = max(cv_scores, key=lambda k: cv_scores[k]["mean_auc"])

    # 2) tune the best model, still on the training split
    search = GridSearchCV(build_candidates(args.seed)[best_name], PARAM_GRIDS[best_name],
                          cv=cv, scoring="roc_auc").fit(X_tr, y_tr)
    model = search.best_estimator_
    print(f"\nBest model: {best_name}  params={search.best_params_}  CV AUC={search.best_score_:.4f}")

    # 3) evaluate once on the untouched test set
    proba = model.predict_proba(X_te)[:, 1]
    pred = model.predict(X_te)
    report = classification_report(y_te, pred, target_names=["malignant", "benign"], output_dict=True)
    test_auc = roc_auc_score(y_te, proba)
    print(f"\nTest ROC AUC = {test_auc:.4f}")
    print(classification_report(y_te, pred, target_names=["malignant", "benign"]))

    # 4) figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["malignant", "benign"],
                                            ax=ax[0], colorbar=False)
    ax[0].set_title("Confusion matrix (test set)")
    RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1], name=best_name)
    ax[1].set_title(f"ROC curve (AUC = {test_auc:.3f})")
    CalibrationDisplay.from_predictions(y_te, proba, n_bins=6, ax=ax[2], name=best_name)
    ax[2].set_title("Calibration")
    plt.tight_layout()
    plt.savefig(out / "evaluation.png", dpi=130)
    plt.close()

    imp = permutation_importance(model, X_te, y_te, n_repeats=30, random_state=args.seed,
                                 scoring="roc_auc")
    order = np.argsort(imp.importances_mean)[-10:]
    plt.figure(figsize=(7, 4.5))
    plt.barh(names[order], imp.importances_mean[order], xerr=imp.importances_std[order])
    plt.xlabel("Drop in test AUC when the feature is shuffled")
    plt.title("Top 10 features (permutation importance)")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=130)
    plt.close()

    # 5) save
    metrics = {"seed": args.seed, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
               "cv_auc": cv_scores, "best_model": best_name,
               "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                               for k, v in search.best_params_.items()},
               "test_auc": round(float(test_auc), 4),
               "test_accuracy": round(float(report["accuracy"]), 4),
               "test_recall_malignant": round(float(report["malignant"]["recall"]), 4),
               "test_precision_malignant": round(float(report["malignant"]["precision"]), 4)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": model, "feature_names": list(names)}, "model.joblib")
    print("\nSaved results/metrics.json, results/*.png and model.joblib")


if __name__ == "__main__":
    main()
