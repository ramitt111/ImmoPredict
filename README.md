<p align="center">
  <img src="docs/assets/hero-banner.png" alt="ImmoPredict — Real Estate Price Prediction" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/NumPy-Gradient%20Descent-4DABCF?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Tests-19%20passed-2EA44F" alt="19 tests passed">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License">
</p>

<h3 align="center">An interactive application to explore housing data, train regression models, and estimate property prices.</h3>

<p align="center">
  Python · Streamlit · scikit-learn · NumPy · Pandas · Plotly
</p>

---

## Overview

**ImmoPredict** is an interactive machine learning application for exploring housing data and estimating property prices from features such as area, number of bedrooms, property age, location, property type, and amenities.

The project compares multiple linear regression with a custom batch gradient descent implementation built with NumPy. It also includes data exploration, model diagnostics, and an interactive prediction interface.

## Preview

<p align="center">
  <img src="docs/assets/data-overview.png" alt="Housing data overview" width="100%">
</p>

<p align="center">
  <img src="docs/assets/model_results.png" alt="Model performance and gradient descent convergence" width="100%">
</p>

<p align="center">
  <img src="docs/assets/ml-pipeline.png" alt="Machine learning pipeline" width="100%">
</p>

*The repository includes a reproducible demonstration dataset. For real-world analysis, import a verified dataset using the documented CSV schema.*

## Features

| Section | Description |
|---|---|
| **Dashboard** | Key indicators, model metrics, actual-vs-predicted plots, and city-level summaries |
| **Data Explorer** | Filters, distributions, correlations, missing-value analysis, previews, and CSV export |
| **ML Lab** | Model comparison, MAE, MSE, RMSE, R², residual analysis, convergence, and coefficients |
| **Interactive Estimator** | Enter property characteristics and generate price predictions |
| **CSV Import** | Load a dataset that follows the documented schema |
| **Methodology** | Review the regression model, training pipeline, metrics, and limitations |

## Tech Stack

- **Python 3.10+**
- **Streamlit** — interactive web application
- **Pandas** — data manipulation
- **NumPy** — custom gradient descent implementation
- **scikit-learn** — preprocessing and linear regression
- **Plotly** — interactive charts
- **pytest** — automated tests

## Getting Started

### Requirements

- Python 3.10 or newer
- `pip`

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ImmoPredict.git
cd ImmoPredict
```

### 2. Create a virtual environment

**Windows — PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** in your browser.

No API key or external account is required.

## How to Use

1. Open the dashboard to review the main indicators.
2. Explore the dataset and inspect distributions and correlations.
3. Open the ML Lab to compare the regression approaches.
4. Use the interactive estimator to enter property characteristics and generate a prediction.
5. Import your own CSV file to run the workflow on another dataset.

## Machine Learning Approach

### Multiple Linear Regression

The model estimates a continuous target from multiple input features:

\[
\widehat{y}_i = w_0 + \sum_{j=1}^{k} w_j x_{ij}
\]

The parameters are estimated by minimizing the mean squared error:

\[
\mathrm{MSE}(\mathbf{w}) =
\frac{1}{n}\sum_{i=1}^{n}(y_i-\widehat{y}_i)^2
\]

### Batch Gradient Descent

The NumPy implementation iteratively updates the model parameters:

\[
w_j^{(t+1)} =
w_j^{(t)}-\alpha
\frac{\partial \mathrm{MSE}}{\partial w_j}
\]

### Training Pipeline

1. Validate the input CSV schema.
2. Split the data into training and test sets.
3. Impute missing numerical and categorical values.
4. Standardize numerical features and one-hot encode categorical features.
5. Train the scikit-learn regression model and the NumPy gradient descent model.
6. Compare both models with a mean-value baseline.
7. Evaluate performance on the held-out test set.

Preprocessing is fitted on the training data and then applied to the test data to help prevent data leakage.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for more technical details.

## Example Results

The following results are reproducible with the demonstration dataset and the default experiment configuration (random seed `42`, 80/20 train-test split, learning rate `0.08`, and 1,600 iterations).

| Model | MAE (TND) | RMSE (TND) | R² |
|---|---:|---:|---:|
| Linear Regression — scikit-learn | 35,868 | 44,647 | 0.9203 |
| Gradient Descent — NumPy | 35,878 | 44,644 | 0.9203 |
| Mean baseline | 128,520 | 159,806 | -0.0212 |

These metrics describe performance on the included demonstration dataset. They should not be interpreted as verified accuracy for real property transactions.

## Dataset

The included CSV file is `data/tunisia_housing_SYNTHETIC.csv`. It contains 1,200 rows and the following features:

| Column | Description |
|---|---|
| `area_m2` | Property area in square meters |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `age_years` | Property age in years |
| `floor` | Floor number |
| `distance_center_km` | Distance to city center in kilometers |
| `city` | City category |
| `property_type` | Property type |
| `parking` | Parking availability |
| `elevator` | Elevator availability |
| `price_tnd` | Target property price in Tunisian dinars |

See [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) for the full schema and CSV import requirements.

### Generate a new demonstration dataset

```bash
python -m scripts.generate_dataset --rows 1200 --seed 2026
```

## Useful Commands

**Train the models and generate metrics:**

```bash
python -m scripts.train
```

This updates `artifacts/metrics.json` and creates `artifacts/model.joblib`.

**Generate predictions from a CSV file:**

```bash
python -m scripts.predict \
  --input data/example_predictions.csv \
  --model artifacts/model.joblib \
  --output artifacts/predictions.csv
```

Run the training command first to create the model file. Only load `.joblib` files from trusted sources.

## Tests

Install the development dependencies and run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Project Structure

```text
ImmoPredict/
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── assets/
│   └── style.css
├── artifacts/
│   └── metrics.json
├── data/
│   ├── example_predictions.csv
│   └── tunisia_housing_SYNTHETIC.csv
├── docs/
│   ├── assets/
│   ├── DATA_DICTIONARY.md
│   ├── DEMO_RESULTS.md
│   └── METHODOLOGY.md
├── immopredict/
├── scripts/
├── tests/
├── .gitignore
├── LICENSE
├── Makefile
├── requirements.txt
└── requirements-dev.txt
```

## Limitations

- Model performance depends on the quality and representativeness of the input dataset.
- A high R² score on demonstration data does not establish accuracy on real property transactions.
- Correlation and regression coefficients do not prove causation.
- Linear regression may produce implausible estimates outside the range of the training data.
- Further work could include verified market data, cross-validation, temporal validation, and comparisons with additional regression algorithms.

## License

This project is distributed under the [MIT License](LICENSE).
