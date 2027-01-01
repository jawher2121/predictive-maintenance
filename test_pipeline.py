"""Check the data contract, preprocessing and persisted model."""

import numpy as np
import pandas as pd
import pytest
from generate_dataset import generate
from model_pipeline import (
    TARGET,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "sensors.csv"
    generate(path)
    return path


def test_seed_and_missing_values(csv_path, tmp_path):
    replicate = tmp_path / "replicate.csv"
    generate(replicate)
    assert csv_path.read_bytes() == replicate.read_bytes()
    rows = pd.read_csv(csv_path)
    assert len(rows) == 1500
    assert rows.isna().sum().sum() == 88
    assert rows[TARGET].notna().all()


def test_train_and_reload(csv_path, tmp_path):
    train, test, y, truth = prepare_data(csv_path)
    assert not train.index.intersection(test.index).size
    model = train_model(train, y)
    np.testing.assert_allclose(model["imputer"].statistics_, train.median())
    restored = load_model(save_model(model, tmp_path / "model.joblib"))
    np.testing.assert_array_equal(model.predict(test), restored.predict(test))
    scores = evaluate_model(restored, test, truth)
    assert np.sum(scores["confusion_matrix"]) == 300
    assert scores["accuracy"] > truth.value_counts(normalize=True).max()


@pytest.mark.parametrize("issue", ["column", "labels"])
def test_reject_bad_inputs(csv_path, issue):
    frame = pd.read_csv(csv_path)
    if issue == "column":
        frame = frame.drop(columns="temperature_c")
    else:
        frame[TARGET] = 1
    frame.to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        prepare_data(csv_path)
