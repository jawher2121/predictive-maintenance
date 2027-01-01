"""Compare fixed alert thresholds using only out-of-fold training scores."""

from pathlib import Path

import numpy as np
from model_pipeline import prepare_data, train_model
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold


def compare(path):
    x, _, y, _ = prepare_data(path)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = np.empty(len(y))
    for fit, valid in folds.split(x, y):
        model = train_model(x.iloc[fit], y.iloc[fit])
        scores[valid] = model.predict_proba(x.iloc[valid])[:, 1]
    print("Threshold | False alarms | Missed cases | Recall")
    for cutoff in (0.30, 0.40, 0.50, 0.60, 0.70):
        _, fp, fn, tp = confusion_matrix(y, scores >= cutoff, labels=[0, 1]).ravel()
        print(f"{cutoff:9.2f} | {fp:12} | {fn:12} | {tp / (tp + fn):6.1%}")


if __name__ == "__main__":
    compare(Path(__file__).with_name("machine_data.csv"))
