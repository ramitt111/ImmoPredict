import numpy as np
import pandas as pd
import pytest

from immopredict.config import REQUIRED_COLUMNS
from immopredict.data import DataValidationError, generate_synthetic_housing, validate_housing_csv


def test_reproducible_generation():
    a = generate_synthetic_housing(100, seed=123)
    b = generate_synthetic_housing(100, seed=123)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == list(REQUIRED_COLUMNS)
    assert (a["price_tnd"] > 0).all()


def test_seed_changes_data():
    a = generate_synthetic_housing(100, 1)
    b = generate_synthetic_housing(100, 2)
    assert not a.equals(b)


def test_missing_column_rejected():
    a = generate_synthetic_housing(80).drop(columns="area_m2")
    with pytest.raises(DataValidationError, match="area_m2"):
        validate_housing_csv(a)


def test_small_dataset_rejected():
    with pytest.raises(DataValidationError, match="50"):
        validate_housing_csv(generate_synthetic_housing(25))


def test_missing_features_can_be_imputed():
    a = generate_synthetic_housing(80)
    a.loc[0, "area_m2"] = np.nan
    a.loc[1, "city"] = None
    result = validate_housing_csv(a)
    assert pd.isna(result.loc[0, "area_m2"])
    assert pd.isna(result.loc[1, "city"])


def test_missing_target_rejected():
    a = generate_synthetic_housing(80)
    a.loc[0, "price_tnd"] = np.nan
    with pytest.raises(DataValidationError, match="price_tnd"):
        validate_housing_csv(a)


def test_non_positive_area_or_price_rejected():
    a = generate_synthetic_housing(80)
    a.loc[0, "area_m2"] = 0
    with pytest.raises(DataValidationError, match="area_m2"):
        validate_housing_csv(a)
    a = generate_synthetic_housing(80)
    a.loc[0, "price_tnd"] = -1
    with pytest.raises(DataValidationError, match="strictement positif"):
        validate_housing_csv(a)


def test_input_dataframe_not_mutated():
    a = generate_synthetic_housing(80)
    a.loc[0, "city"] = None
    b = a.copy(deep=True)
    validate_housing_csv(a)
    pd.testing.assert_frame_equal(a,b)
