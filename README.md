# King County House Price Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit--learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

## Description

An end-to-end regression project that estimates residential sale prices using the King County house sales dataset. The baseline model uses living area, bedroom count, and ZIP code as input features, with a Random Forest Regressor to predict house prices. The notebook demonstrates data inspection, basic cleaning, preprocessing, model training, evaluation, and an example prediction.

## Tech Stack

- **Language:** Python
- **Data analysis:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Development:** Jupyter Notebook
- **Visualization:** Matplotlib, Seaborn (available for future EDA charts)

## Key Features

- Loads the dataset from a project-relative path.
- Inspects dataset structure, data types, missing values, and descriptive statistics.
- Filters records with invalid bedroom counts (`bedrooms <= 0` or `bedrooms >= 30`).
- Uses `sqft_living`, `bedrooms`, and `zipcode` to predict `price`.
- Applies median imputation and one-hot encoding inside a Scikit-learn preprocessing pipeline.
- Trains a Random Forest regression model.
- Evaluates predictions with MAE, RMSE, and R².
- Demonstrates prediction for a sample property.

## Process & Learnings

The workflow starts with data inspection and a focused data-quality rule for bedroom counts. The data is then split into training and test sets. Preprocessing is fitted only on the training data through a `ColumnTransformer` and `Pipeline`, helping prevent preprocessing leakage and ensuring the same transformations are applied during inference. ZIP codes are handled as categorical data rather than continuous numbers.

**Current scope:** this is a baseline model using three selected features. No performance score is published here because results depend on the exact dataset file and have not been verified in this repository package.

**Potential improvements:**

- Expand feature selection with additional property, condition, and location attributes.
- Add exploratory visualizations and residual/error analysis.
- Compare Random Forest with Linear Regression, Gradient Boosting, and other regressors.
- Use cross-validation and hyperparameter tuning.
- Save the fitted pipeline and build a small prediction API or web interface.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/SirShadmehr/kc-house-price-prediction.git
cd kc-house-price-prediction
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Place the CSV file named `kc_house_data.csv` inside the `data/` directory:

```text
data/kc_house_data.csv
```

The dataset is not bundled with this repository. Make sure you have the right to use and redistribute your copy before publishing it.

### 5. Launch the notebook

```bash
jupyter notebook
```

Open `notebooks/kc_house_data.ipynb` and run the cells from top to bottom.

## Video Preview / Live Demo

- **Live demo:** Not available yet.
- **Video preview:** Add a link here when a project walkthrough is published.

---

*Built as a practical Machine Learning regression project.*
