"""Leakage-safe training and evaluation for King County house prices."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TARGET = "price"
REQUIRED_COLUMNS = {TARGET, "sqft_living", "bedrooms", "zipcode"}
NUMERIC_CANDIDATES = [
    "sqft_living", "bedrooms", "bathrooms", "floors", "waterfront", "view",
    "condition", "grade", "sqft_above", "sqft_basement", "yr_built",
    "yr_renovated", "lat", "long", "sqft_living15", "sqft_lot15",
]
CATEGORICAL_CANDIDATES = ["zipcode"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the source CSV; raw data stays outside version control."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Expected data/kc_house_data.csv.")
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    for column in REQUIRED_COLUMNS:
        if column != "zipcode":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.dropna(subset=[TARGET, "sqft_living", "bedrooms", "zipcode"])
    frame = frame.loc[(frame[TARGET] > 0) & (frame["sqft_living"] > 0)]
    frame = frame.loc[(frame["bedrooms"] > 0) & (frame["bedrooms"] < 30)].copy()
    if len(frame) < 10:
        raise ValueError("At least 10 valid rows are required after data-quality filtering.")
    frame["zipcode"] = frame["zipcode"].astype(str).str.replace(r"\\.0$", "", regex=True)
    return frame.reset_index(drop=True)


def build_pipeline(model_name: str, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Create a fresh preprocessing/model pipeline for every CV fold."""
    transformers = []
    if numeric_features:
        numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        transformers.append(("numeric", numeric, numeric_features))
    if categorical_features:
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical, categorical_features))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    estimators = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    if model_name not in estimators:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preprocessor", preprocessor), ("regressor", estimators[model_name])])


def train_and_evaluate(
    data_path: str | Path,
    model_path: str | Path = "models/house_price_pipeline.joblib",
    metrics_path: str | Path = "reports/metrics.json",
    test_size: float = 0.20,
    cv_folds: int = 3,
) -> dict[str, Any]:
    """Select a model using training-only CV, then evaluate once on the holdout set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    frame = load_dataset(data_path)
    numeric_features = [c for c in NUMERIC_CANDIDATES if c in frame.columns]
    categorical_features = [c for c in CATEGORICAL_CANDIDATES if c in frame.columns]
    feature_columns = numeric_features + categorical_features
    X, y = frame[feature_columns], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    if len(X_train) < cv_folds:
        raise ValueError("Training data must contain at least cv_folds rows.")
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, dict[str, float]] = {}
    candidates = ["linear_regression", "random_forest", "extra_trees"]
    for name in candidates:
        pipeline = build_pipeline(name, numeric_features, categorical_features)
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise",
        )["test_score"]
        cv_results[name] = {
            "mae_mean": float(-np.mean(scores)),
            "mae_std": float(np.std(-scores)),
        }
    selected_name = min(cv_results, key=lambda name: cv_results[name]["mae_mean"])
    selected_model = build_pipeline(selected_name, numeric_features, categorical_features)
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)
    test_metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    model_path, metrics_path = Path(model_path), Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_path)
    report = {
        "selected_model": selected_name,
        "features": feature_columns,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cross_validation": cv_results,
        "test_metrics": test_metrics,
        "note": "The test set is held out for final evaluation and is not used for model selection.",
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict(model_path: str | Path, records: pd.DataFrame) -> np.ndarray:
    """Load a trained pipeline and predict prices for feature records."""
    model = joblib.load(model_path)
    return model.predict(records)
