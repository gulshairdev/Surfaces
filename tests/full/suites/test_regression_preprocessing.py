"""Cross-validation and parameter interactions for the regression pipeline."""

import numpy as np
import pytest

pytestmark = pytest.mark.ml


@pytest.fixture
def pipeline_function():
    pytest.importorskip("sklearn")
    from surfaces.test_functions.machine_learning import RegressionPreprocessingFunction

    return RegressionPreprocessingFunction(cv=2)


@pytest.fixture
def params(pipeline_function):
    return {key: values[0] for key, values in pipeline_function.search_space.items()}


def test_preprocessing_fits_inside_each_fold(pipeline_function, params, monkeypatch):
    from sklearn.datasets import load_diabetes
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    X, y = load_diabetes(return_X_y=True)
    X[::4, 0] = np.nan
    monkeypatch.setattr(pipeline_function, "_dataset_loader", lambda: (X, y))
    params.update(
        imputer_strategy="median",
        feature_transform="polynomial_2",
        feature_selection_k=15,
        model__alpha=0.1,
    )
    reference = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        PolynomialFeatures(2, include_bias=False),
        SelectKBest(f_regression, k=15),
        Ridge(alpha=0.1),
    )
    expected = cross_val_score(reference, X, y, cv=2, scoring="r2").mean()
    assert pipeline_function(params) == pytest.approx(expected)


def test_gradient_boosting_ignores_alpha(pipeline_function, params):
    params.update(model="gb", scaler="none", feature_selection_k="all")
    assert pipeline_function(params) == pytest.approx(
        pipeline_function({**params, "model__alpha": 100.0})
    )


@pytest.mark.parametrize(
    ("model", "scaler", "transform"),
    [
        ("lasso", "robust", "log1p"),
        ("elastic_net", "minmax", "polynomial_3"),
        ("ridge", "standard", "none"),
    ],
)
def test_finite_scores_with_large_k(pipeline_function, params, model, scaler, transform):
    params.update(
        model=model,
        scaler=scaler,
        feature_transform=transform,
        feature_selection_k=20,
        model__alpha=1.0,
    )
    assert np.isfinite(pipeline_function(params))
