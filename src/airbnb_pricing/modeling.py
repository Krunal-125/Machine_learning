"""Model training and evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor


@dataclass
class ModelPerformance:
    """Container for regression evaluation metrics."""

    name: str
    train_r2: float
    test_r2: float
    train_rmse: float
    test_rmse: float
    train_rss: float
    test_rss: float
    estimator: RegressorMixin

    def as_dict(self) -> Dict[str, float]:
        """Return a flattened representation suitable for DataFrame construction."""
        return {
            "train_r2": self.train_r2,
            "test_r2": self.test_r2,
            "train_rmse": self.train_rmse,
            "test_rmse": self.test_rmse,
            "train_rss": self.train_rss,
            "test_rss": self.test_rss,
        }


def train_default_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Dict[str, RegressorMixin]:
    """Train the baseline set of regressors used for comparison."""
    models: Dict[str, RegressorMixin] = {}

    linear = LinearRegression()
    linear.fit(X_train, y_train)
    models["Linear Regression"] = linear

    forest = RandomForestRegressor(n_estimators=100, max_depth=30, random_state=13)
    forest.fit(X_train, y_train)
    models["Random Forest"] = forest

    knn = _train_knn(X_train, y_train)
    models["KNeighbors"] = knn

    return models


def _train_knn(X_train: pd.DataFrame, y_train: pd.Series) -> RegressorMixin:
    """Fit a KNN regressor with a simple grid-search over ``n_neighbors``."""
    param_grid = {"n_neighbors": list(range(1, 51))}
    search = GridSearchCV(
        KNeighborsRegressor(),
        param_grid=param_grid,
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def evaluate_model(
    name: str,
    estimator: RegressorMixin,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> ModelPerformance:
    """Evaluate a single estimator on standard regression metrics."""
    train_pred = estimator.predict(X_train)
    test_pred = estimator.predict(X_test)

    train_rss = float(np.sum((y_train - train_pred) ** 2))
    test_rss = float(np.sum((y_test - test_pred) ** 2))

    return ModelPerformance(
        name=name,
        train_r2=float(r2_score(y_train, train_pred)),
        test_r2=float(r2_score(y_test, test_pred)),
        train_rmse=float(np.sqrt(mean_squared_error(y_train, train_pred))),
        test_rmse=float(np.sqrt(mean_squared_error(y_test, test_pred))),
        train_rss=train_rss,
        test_rss=test_rss,
        estimator=estimator,
    )


def evaluate_models(
    models: Dict[str, RegressorMixin],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[List[ModelPerformance], pd.DataFrame]:
    """Evaluate multiple models and return structured results."""
    performances = [
        evaluate_model(name, estimator, X_train, y_train, X_test, y_test)
        for name, estimator in models.items()
    ]
    summary = pd.DataFrame(
        {perf.name: perf.as_dict() for perf in performances}
    ).T.sort_index()
    return performances, summary

