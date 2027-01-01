"""Reusable predictive maintenance pipeline."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_kpa",
    "operating_hours",
    "humidity_pct",
]
TARGET = "maintenance_required"


def prepare_data(csv_path):
    """Load and validate the CSV, then return a reproducible stratified 80/20 split.

    Imputation and scaling are fitted inside train_model on training data only.
    Returns X_train, X_test, y_train, y_test.
    """
    df = pd.read_csv(csv_path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y = df[TARGET]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError(
            "Target must contain both classes 0 and 1, with no missing values."
        )
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_model(X_train, y_train):
    """Fit median imputation, standardization and logistic regression on training data."""
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    return model.fit(X_train, y_train)


def evaluate_model(model, X_test, y_test):
    """Return classification metrics and a confusion matrix on held-out data."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }


def save_model(model, model_path):
    """Save the complete fitted pipeline, including preprocessing, to a Joblib file."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(model_path):
    """Load a trusted Joblib model file. Never load untrusted serialized objects."""
    return joblib.load(model_path)
