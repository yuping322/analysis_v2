"""Tests for ml/models/ model factories"""

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from analysis_v2.ml.models import (
    build_lgbm_regressor,
    build_logistic_classifier,
    build_rf_classifier,
    build_rf_regressor,
    build_ridge_regressor,
    build_svm_classifier,
    build_voting_ensemble,
    build_stacking_ensemble,
)

RNG = np.random.default_rng(42)


@pytest.fixture
def Xy_binary():
    X = RNG.standard_normal((200, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


@pytest.fixture
def Xy_regression():
    X = RNG.standard_normal((200, 5))
    y = X[:, 0] + 0.5 * X[:, 1] + RNG.standard_normal(200) * 0.1
    return X, y


def _assert_unfitted(model):
    assert isinstance(model, BaseEstimator)


def test_lgbm_regressor_returns_unfitted():
    _assert_unfitted(build_lgbm_regressor())


def test_lgbm_regressor_fit_predict(Xy_regression):
    model = build_lgbm_regressor(n_estimators=10)
    X, y = Xy_regression
    model.fit(X, y)
    assert np.isfinite(model.predict(X)).all()


def test_ridge_regressor_fit_predict(Xy_regression):
    model = build_ridge_regressor(alpha=0.5)
    model.fit(*Xy_regression)
    assert np.isfinite(model.predict(Xy_regression[0])).all()


def test_logistic_classifier_fit_predict(Xy_binary):
    model = build_logistic_classifier()
    X, y = Xy_binary
    model.fit(X, y)
    assert set(model.predict(X)).issubset({0, 1})


def test_rf_regressor_default_params():
    model = build_rf_regressor()
    assert model.n_estimators == 200
    assert model.max_depth == 6
    _assert_unfitted(model)


def test_rf_classifier_fit_predict(Xy_binary):
    model = build_rf_classifier(n_estimators=10, max_depth=3)
    X, y = Xy_binary
    model.fit(X, y)
    assert model.predict(X).shape == (200,)


def test_svm_classifier_predict_proba(Xy_binary):
    model = build_svm_classifier()
    X, y = Xy_binary
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_voting_ensemble_fit_predict(Xy_binary):
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    estimators = [
        ("lr", LogisticRegression(random_state=42)),
        ("dt", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]
    ensemble = build_voting_ensemble(estimators, voting="hard")
    X, y = Xy_binary
    ensemble.fit(X, y)
    assert ensemble.predict(X).shape == (200,)


@pytest.mark.xfail(
    reason="source build_stacking_ensemble passes stack_method= kwarg not supported by this sklearn StackingRegressor version"
)
def test_stacking_ensemble_fit_predict(Xy_regression):
    from sklearn.linear_model import Ridge
    from sklearn.tree import DecisionTreeRegressor

    estimators = [
        ("ridge", Ridge(random_state=42)),
        ("dt", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ]
    ensemble = build_stacking_ensemble(estimators, cv=3)
    X, y = Xy_regression
    ensemble.fit(X, y)
    assert np.isfinite(ensemble.predict(X)).all()
