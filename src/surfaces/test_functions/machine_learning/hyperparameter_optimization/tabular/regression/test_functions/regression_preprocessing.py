"""Joint preprocessing and model selection for tabular regression."""

from typing import Any

import numpy as np

from .._base_regression import BaseRegression
from ..datasets import DATASETS


def _signed_log1p(x):
    """Keep the sign of negative features produced by centering."""
    return np.sign(x) * np.log1p(np.abs(x))


class RegressionPreprocessingFunction(BaseRegression):
    """Maximize mean cross-validated R² over a full preprocessing pipeline.

    Parameters
    ----------
    dataset : str, default="diabetes"
        One of "diabetes", "california", "friedman1", "friedman2" or "linear".
    cv : int, default=5
        Number of cross-validation folds (2, 3, 5 or 10).
    objective : str, default="maximize"
        Direction of optimization.

    Notes
    -----
    Each fold fits its own preprocessing steps. The log1p option uses
    sign(x) * log1p(abs(x)) so it works after centering. Gradient boosting
    ignores model__alpha. Selecting "all" skips feature selection.
    """

    _name_ = "regression_preprocessing"
    _dependencies = {"ml": ["sklearn"]}
    available_datasets = list(DATASETS)
    available_cv = [2, 3, 5, 10]
    para_names = [
        "imputer_strategy",
        "scaler",
        "feature_transform",
        "feature_selection_k",
        "model",
        "model__alpha",
    ]
    imputer_strategy_default = ["mean", "median", "most_frequent"]
    scaler_default = ["standard", "minmax", "robust", "none"]
    feature_transform_default = ["none", "polynomial_2", "polynomial_3", "log1p"]
    feature_selection_k_default = [5, 10, 15, 20, "all"]
    model_default = ["ridge", "lasso", "elastic_net", "gb"]
    model__alpha_default = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    def __init__(
        self, dataset: str = "diabetes", cv: int = 5, objective: str = "maximize", **kwargs: Any
    ) -> None:
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset '{dataset}'. Available: {self.available_datasets}")
        if cv not in self.available_cv:
            raise ValueError(f"Invalid cv={cv}. Available: {self.available_cv}")
        self.dataset = dataset
        self.cv = cv
        self._dataset_loader = DATASETS[dataset]
        super().__init__(objective=objective, **kwargs)

    def _get_surrogate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        return {**params, "dataset": self.dataset, "cv": self.cv}

    def _ml_objective(self, params: dict[str, Any]) -> float:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.feature_selection import SelectKBest, f_regression
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import ElasticNet, Lasso, Ridge
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import (
            FunctionTransformer,
            MinMaxScaler,
            PolynomialFeatures,
            RobustScaler,
            StandardScaler,
        )

        X, y = self._get_training_data()
        steps = [("imputer", SimpleImputer(strategy=params["imputer_strategy"]))]
        scalers = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
        if params["scaler"] != "none":
            steps.append(("scaler", scalers[params["scaler"]]()))

        transform = params["feature_transform"]
        n_features = X.shape[1]
        if transform == "log1p":
            steps.append(("transform", FunctionTransformer(_signed_log1p)))
        elif transform in ("polynomial_2", "polynomial_3"):
            from math import comb

            degree = 2 if transform == "polynomial_2" else 3
            steps.append(("transform", PolynomialFeatures(degree=degree, include_bias=False)))
            n_features = comb(n_features + degree, degree) - 1
        elif transform != "none":
            raise ValueError(f"Unknown feature transform: {transform}")

        k = params["feature_selection_k"]
        if k != "all" and int(k) < n_features:
            steps.append(("select", SelectKBest(f_regression, k=int(k))))

        if params["model"] == "gb":
            model = GradientBoostingRegressor(random_state=42)
        else:
            linear_models = {"ridge": Ridge, "lasso": Lasso, "elastic_net": ElasticNet}
            model = linear_models[params["model"]](alpha=params["model__alpha"])
        steps.append(("model", model))
        scores = cross_val_score(
            Pipeline(steps), X, y, cv=self.cv, scoring="r2", error_score="raise"
        )
        return float(scores.mean())
