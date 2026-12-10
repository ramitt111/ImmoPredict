"""Linear regression by scikit-learn and by an educational batch gradient descent.

Preprocessing is fit ONLY on training data, to avoid train/test leakage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET
from .data import validate_housing_csv


class GradientDescentRegressor:
    """Multiple linear regression optimized with batch gradient descent.

    Training targets are standardized INTERNALLY to make the same learning rate
    usable when the price unit is TND. Predictions are returned in original TND.
    Input features must be preprocessed and scaled as appropriate beforehand.
    """

    def __init__(self, learning_rate: float = 0.08, max_iter: int = 1600,
                 tol: float = 1e-11):
        if not 0 < learning_rate <= 0.5:
            raise ValueError("learning_rate must be in (0, 0.5]")
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientDescentRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Invalid X and y shapes")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite values")
        self.target_mean_ = float(y.mean())
        self.target_scale_ = float(y.std()) or 1.0
        y_std = (y - self.target_mean_) / self.target_scale_
        self.coef_ = np.zeros(X.shape[1], dtype=float)
        self.intercept_ = 0.0
        self.loss_history_ = []
        previous_loss = float("inf")
        stale = 0
        for _ in range(self.max_iter):
            residual = X @ self.coef_ + self.intercept_ - y_std
            # MSE gradient: d/dw = (2/n) X.T @ (Xw+b-y).
            grad_w = 2 * (X.T @ residual) / len(y)
            grad_b = 2 * float(residual.mean())
            self.coef_ -= self.learning_rate * grad_w
            self.intercept_ -= self.learning_rate * grad_b
            new_residual = X @ self.coef_ + self.intercept_ - y_std
            loss = float(np.mean(new_residual ** 2))
            if not np.isfinite(loss):
                raise FloatingPointError("Gradient descent diverged; lower learning rate")
            self.loss_history_.append(loss)
            if previous_loss - loss >= 0 and previous_loss - loss < self.tol:
                stale += 1
            else:
                stale = 0
            previous_loss = loss
            if stale >= 15:
                break
        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict")
        X = np.asarray(X, dtype=float)
        return (X @ self.coef_ + self.intercept_) * self.target_scale_ + self.target_mean_

    def coefficients_in_tnd(self) -> tuple[float, np.ndarray]:
        """Return post-transform-space intercept and coefficients in TND."""
        return self.intercept_ * self.target_scale_ + self.target_mean_, self.coef_ * self.target_scale_


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categories = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, list(NUMERIC_FEATURES)),
        ("cat", categories, list(CATEGORICAL_FEATURES)),
    ], remainder="drop", verbose_feature_names_out=False)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R²": float(r2_score(y_true, y_pred)),
    }


@dataclass
class Experiment:
    preprocessor: ColumnTransformer
    models: dict[str, object]
    metrics: dict[str, dict[str, float]]
    y_test: np.ndarray
    X_test: pd.DataFrame
    predictions_test: dict[str, np.ndarray]
    y_train: np.ndarray
    predictions_train: dict[str, np.ndarray]
    test_size: float
    seed: int

    def predict(self, property_features: pd.DataFrame, algorithm: str = "MCO (scikit-learn)") -> np.ndarray:
        if algorithm not in self.models:
            raise ValueError("Unknown algorithm")
        return self.models[algorithm].predict(self.preprocessor.transform(property_features[list(FEATURES)]))

    def coefficients(self, algorithm: str = "MCO (scikit-learn)") -> pd.DataFrame:
        model = self.models[algorithm]
        if isinstance(model, GradientDescentRegressor):
            _, coefs = model.coefficients_in_tnd()
        else:
            coefs = model.coef_
        return pd.DataFrame({
            "Variable transformée": self.preprocessor.get_feature_names_out(),
            "Coefficient (TND)": coefs,
        }).sort_values("Coefficient (TND)", key=abs, ascending=False)


def fit_experiment(df: pd.DataFrame, *, test_size: float = 0.20,
                   seed: int = 42, learning_rate: float = 0.08,
                   max_iter: int = 1600) -> Experiment:
    """Train/holdout evaluation: least squares, gradient descent, mean baseline."""
    if not .1 <= test_size <= .4:
        raise ValueError("test_size must be between 0.10 and 0.40")
    clean = validate_housing_csv(df)
    X_train, X_test, y_train, y_test = train_test_split(
        clean[list(FEATURES)], clean[TARGET].to_numpy(dtype=float),
        test_size=test_size, random_state=seed,
    )
    preprocessor = build_preprocessor()
    A_train = np.asarray(preprocessor.fit_transform(X_train), dtype=float)
    A_test = np.asarray(preprocessor.transform(X_test), dtype=float)

    least_squares = LinearRegression().fit(A_train, y_train)
    gradient = GradientDescentRegressor(learning_rate, max_iter).fit(A_train, y_train)
    models = {"MCO (scikit-learn)": least_squares, "Gradient (maison)": gradient}
    predictions_test = {name: model.predict(A_test) for name, model in models.items()}
    predictions_train = {name: model.predict(A_train) for name, model in models.items()}
    baseline = np.full(len(y_test), float(y_train.mean()))
    metrics = {name: calculate_metrics(y_test, pred) for name, pred in predictions_test.items()}
    metrics["Baseline (moyenne)"] = calculate_metrics(y_test, baseline)
    return Experiment(
        preprocessor, models, metrics,
        np.asarray(y_test), X_test.copy(), predictions_test,
        np.asarray(y_train), predictions_train, test_size, seed,
    )
