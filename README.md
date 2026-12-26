# King County House Price Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://github.com/SirShadmehr/kc_house_price/actions/workflows/ci.yml/badge.svg)](https://github.com/SirShadmehr/kc_house_price/actions/workflows/ci.yml)

An end-to-end regression project for estimating residential sale prices from the King County house-sales dataset. The project compares linear regression, random forest, and extra trees models, selects a candidate using cross-validation on the training partition, and evaluates the selected pipeline once on a held-out test set.

## What this project demonstrates

- Reproducible, command-line model training in an installable Python package.
- Data validation and focused handling of invalid target, living-area, and bedroom records.
- Numeric median imputation and categorical one-hot encoding inside a scikit-learn Pipeline.
- ZIP codes treated as categories rather than continuous measurements.
- Training-only cross-validation for model selection; the test set is reserved for final evaluation.
- MAE, RMSE, and R² reporting, plus a serialized preprocessing/model pipeline.
- Automated tests and GitHub Actions CI.

## Repository structure

~~~text
.
├── data/                 # Add kc_house_data.csv locally (not committed)
├── models/               # Generated model artifact (not committed)
├── notebooks/            # Exploratory notebook
├── reports/              # Generated metrics JSON
├── src/kc_house_price/   # Reusable training and prediction code
├── tests/                # Unit and integration tests
├── .github/workflows/    # CI workflow
├── pyproject.toml
└── README.md
~~~

## Dataset

This project expects a CSV named kc_house_data.csv at data/kc_house_data.csv. The dataset is intentionally not bundled with the repository. Obtain a copy from a source whose terms permit your intended use and place it in data/.

Required columns: price, sqft_living, bedrooms, and zipcode.

Additional available predictors are used automatically when present: bathrooms, floors, waterfront, view, condition, grade, sqft_above, sqft_basement, yr_built, yr_renovated, lat, long, sqft_living15, and sqft_lot15. Identifier and sale-date columns are not used as predictors in this baseline.

## Quickstart

Create a virtual environment and install the project:

~~~bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,notebook]"
~~~

Place the CSV in data/, then train:

~~~bash
kc-house-price-train
~~~

Or use the module directly:

~~~bash
python -m kc_house_price.cli --data data/kc_house_data.csv --model models/house_price_pipeline.joblib --metrics reports/metrics.json
~~~

The command writes a reusable pipeline to models/ and a JSON report to reports/. To run tests without the dataset:

~~~bash
python -m pytest -q
~~~

To explore the original analysis notebook, launch Jupyter and open notebooks/kc_house_data.ipynb.

## Evaluation protocol

A fixed random seed makes the split reproducible. Candidate models are compared using K-fold mean absolute error on the training partition only. The lowest-CV-MAE candidate is refit on all training data, then scored once on the untouched test partition. All imputers and encoders are fitted inside each CV fold by the pipeline, preventing preprocessing leakage.

Metrics are written to reports/metrics.json; no score is hard-coded in this README because the dataset is supplied locally and results should be generated from the exact file used.

## Limitations and responsible use

This is an educational baseline, not a professional property valuation. The selected feature set is intentionally limited, geographic and temporal market shifts are not modeled, and predictions may be inaccurate for unusual properties or changing market conditions. Do not use the output as the sole basis for financial or real-estate decisions.

## License

No license is currently specified. All rights to the source code remain with its author unless a license is added.
