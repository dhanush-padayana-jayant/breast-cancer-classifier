# Breast Cancer Classifier

An end-to-end, leakage-safe machine learning pipeline that classifies tumours as malignant or benign from 30 cell-nucleus measurements (Wisconsin Diagnostic Breast Cancer dataset, bundled with scikit-learn, 569 samples).

This is a learning project, not a medical tool.

## What it does

1. Splits the data once into train (80%) and test (20%), stratified by class.
2. Compares logistic regression, an RBF SVM and a random forest with 5-fold cross-validation on the training split only.
3. Tunes the best model with a grid search, again on the training split only.
4. Evaluates the final model once on the untouched test set.
5. Saves a confusion matrix, ROC curve, calibration plot and permutation feature importance.

Scaling lives inside each scikit-learn `Pipeline`, so it is fitted inside every CV fold and test data never influences preprocessing.

## Results (seed 42)

| Model | 5-fold CV ROC AUC |
|---|---|
| Logistic regression | 0.996 +/- 0.005 |
| SVM (RBF) | 0.996 +/- 0.005 |
| Random forest | 0.990 +/- 0.007 |

Selected model: logistic regression (C = 1). On the 114 held-out samples:

| Metric | Value |
|---|---|
| ROC AUC | 0.995 |
| Accuracy | 0.983 |
| Malignant recall | 0.976 |
| Malignant precision | 0.976 |

Missing a malignant tumour is the costly error, so recall on the malignant class is the number to watch. With only 114 test samples these figures carry real uncertainty: one extra mistake moves accuracy by about 1 point. Full numbers are in [`results/metrics.json`](results/metrics.json).

![evaluation](results/evaluation.png)
![importance](results/feature_importance.png)

## Run it

```bash
pip install -r requirements.txt
python train.py                 # trains, writes results/ and model.joblib
python predict.py --demo 5      # score 5 random rows
python predict.py --csv new.csv # score your own CSV (30 feature columns, dataset column names)
python -m pytest -q             # tests
```

Options for `train.py`: `--seed`, `--test_size`, `--out`.

## Limitations

- This dataset is small and clean, and near-perfect scores are common on it. It says little about performance on data from a different hospital or scanner.
- The model has not been validated clinically.

## Author

Dhanush Padayana Jayant
