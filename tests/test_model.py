import numpy as np
import pandas as pd
import pytest

from immopredict.data import generate_synthetic_housing
from immopredict.model import GradientDescentRegressor, fit_experiment


@pytest.fixture(scope="module")
def experiment():
    return fit_experiment(generate_synthetic_housing(650,2026), max_iter=1200)


def test_models_beat_mean_baseline(experiment):
    baseline = experiment.metrics["Baseline (moyenne)"]["RMSE"]
    for name in ["MCO (scikit-learn)","Gradient (maison)"]:
        assert experiment.metrics[name]["RMSE"] < 0.65 * baseline
        assert experiment.metrics[name]["R²"] > .75


def test_gradient_approaches_least_squares(experiment):
    a = experiment.metrics["MCO (scikit-learn)"]["RMSE"]
    b = experiment.metrics["Gradient (maison)"]["RMSE"]
    assert abs(a-b)/a < .04


def test_gradient_loss_reduces(experiment):
    gd = experiment.models["Gradient (maison)"]
    assert gd.loss_history_[-1] < gd.loss_history_[0]
    assert np.isfinite(gd.loss_history_).all()
    assert gd.n_iter_ <= 1200


def test_prediction_single_and_batch(experiment):
    two = experiment.X_test.head(2)
    a = experiment.predict(two,"MCO (scikit-learn)")
    b = experiment.predict(two.iloc[:1],"MCO (scikit-learn)")
    assert len(a) == 2
    assert np.isclose(a[0],b[0])


def test_coefficients_length(experiment):
    coefs = experiment.coefficients("MCO (scikit-learn)")
    assert len(coefs)==len(experiment.preprocessor.get_feature_names_out())
    assert coefs["Coefficient (TND)"].notna().all()


def test_stable_test_split():
    d = generate_synthetic_housing(100,42)
    a = fit_experiment(d,seed=42,max_iter=200)
    b = fit_experiment(d,seed=42,max_iter=200)
    np.testing.assert_allclose(a.y_test,b.y_test)
    np.testing.assert_allclose(a.predictions_test["MCO (scikit-learn)"],b.predictions_test["MCO (scikit-learn)"])


def test_train_only_imputation():
    d = generate_synthetic_housing(200,100)
    # Inject missing values in both train/test; must fit without error.
    d.loc[:16,"area_m2"] = np.nan
    d.loc[25:30,"city"] = None
    model = fit_experiment(d,max_iter=150)
    assert np.isfinite(model.predictions_test["MCO (scikit-learn)"]).all()


def test_gradient_known_linear_problem():
    rng=np.random.default_rng(7)
    X=rng.normal(size=(250,2))
    y=30+4*X[:,0]-6*X[:,1]
    model=GradientDescentRegressor(.1,1000).fit(X,y)
    np.testing.assert_allclose(model.predict(X),y,rtol=0,atol=.01)


def test_gradient_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        GradientDescentRegressor(-.1)
    with pytest.raises(ValueError):
        GradientDescentRegressor().fit(np.array([[float('nan')]]),np.array([1.]))


def test_unknown_category_handled(experiment):
    sample=experiment.X_test.head(1).copy()
    sample.loc[:,"city"]="Ville_inconnue"
    with pytest.warns(UserWarning,match="unknown categories"):
        result=experiment.predict(sample)
    assert np.isfinite(result).all()
