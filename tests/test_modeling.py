import numpy as np
import pandas as pd
import pytest

from kc_house_price.modeling import load_dataset, train_and_evaluate


def make_dataset(path, rows=60):
    rng = np.random.default_rng(42)
    sqft = rng.integers(800, 3500, size=rows)
    bedrooms = rng.integers(1, 6, size=rows)
    zipcode = rng.choice(["98001", "98002", "98003"], size=rows)
    price = 100_000 + sqft * 180 + bedrooms * 12_000 + rng.normal(0, 15_000, rows)
    pd.DataFrame({
        "price": price, "sqft_living": sqft, "bedrooms": bedrooms,
        "zipcode": zipcode, "bathrooms": rng.uniform(1, 4, rows),
        "grade": rng.integers(5, 12, rows),
    }).to_csv(path, index=False)


def test_load_dataset_validates_and_filters(tmp_path):
    path = tmp_path / "houses.csv"
    make_dataset(path)
    frame = load_dataset(path)
    assert len(frame) == 60
    assert frame["zipcode"].dtype == object
    assert (frame["price"] > 0).all()


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_dataset_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"price": [1], "bedrooms": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_training_selects_saves_and_reports(tmp_path):
    data = tmp_path / "houses.csv"
    model = tmp_path / "model.joblib"
    metrics = tmp_path / "metrics.json"
    make_dataset(data)
    report = train_and_evaluate(data, model, metrics, cv_folds=3)
    assert report["selected_model"] in {"linear_regression", "random_forest", "extra_trees"}
    assert set(report["test_metrics"]) == {"mae", "rmse", "r2"}
    assert model.is_file() and metrics.is_file()
