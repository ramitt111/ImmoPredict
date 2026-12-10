"""Reproducible synthetic demo data and strict-but-useful CSV schema checks.

No observations here are scraped listings or real market valuations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CITIES, CITY_PREMIUM, FEATURES, NUMERIC_FEATURES,
    CATEGORICAL_FEATURES, PROPERTY_TYPES, REQUIRED_COLUMNS, TARGET,
)


class DataValidationError(ValueError):
    """Input data is not suitable for fitting this project's model."""


def generate_synthetic_housing(n: int = 1200, seed: int = 2026) -> pd.DataFrame:
    """Create coherent *fictional* Tunisian housing records for teaching.

    The price-generating equation has been chosen for an explainable classroom
    demo; its coefficients MUST NOT be read as market statistics.
    """
    if n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    cities = rng.choice(CITIES, n, p=[.23, .11, .17, .14, .12, .08, .08, .07])
    kinds = rng.choice(PROPERTY_TYPES, n, p=[.70, .22, .08])
    base_area = np.where(kinds == "Villa", 230, np.where(kinds == "Maison", 155, 100))
    area = np.clip(np.rint(base_area + rng.normal(0, 37, n)), 38, 410).astype(int)
    bedrooms = np.clip(np.rint(area / 43 + rng.normal(0, .65, n)), 1, 8).astype(int)
    bathrooms = np.clip(np.rint(bedrooms / 2.2 + rng.normal(.25, .45, n)), 1, 5).astype(int)
    age = rng.integers(0, 36, n)
    floors = rng.integers(0, 9, n)
    floors = np.where(kinds == "Appartement", floors, 0)
    distance = np.round(rng.uniform(.5, 21, n), 1)
    parking = np.where(rng.random(n) < np.where(kinds == "Appartement", .47, .8), "Oui", "Non")
    elevator = np.where((kinds == "Appartement") & (rng.random(n) < .70), "Oui", "Non")

    city_effect = np.array([CITY_PREMIUM[c] for c in cities])
    kind_effect = np.select([kinds == "Villa", kinds == "Maison"], [140000, 45000], default=0)
    noise = rng.normal(0, 43000, n)
    price = (
        25000 + 2250 * area + 8500 * bedrooms + 13000 * bathrooms
        - 2050 * age + 1350 * floors - 4600 * distance
        + city_effect + kind_effect + (parking == "Oui") * 19000
        + (elevator == "Oui") * 12000 + noise
    )
    # All target values stay positive by design. Rounding is for readable prices.
    price = (np.maximum(price, 65000) / 1000).round().astype(int) * 1000
    return pd.DataFrame({
        "area_m2": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "floor": floors, "distance_center_km": distance,
        "city": cities, "property_type": kinds, "parking": parking,
        "elevator": elevator, TARGET: price,
    }, columns=REQUIRED_COLUMNS)


def validate_housing_csv(df: pd.DataFrame, min_rows: int = 50) -> pd.DataFrame:
    """Validate and coerce an uploaded dataset; do not mutate caller input.

    Missing *features* are allowed for imputation. Missing target values are not.
    Rows must have strictly positive area and price, if those values are present.
    """
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise DataValidationError("Colonnes obligatoires manquantes : " + ", ".join(sorted(missing)))
    if len(df) < min_rows:
        raise DataValidationError(f"Au moins {min_rows} lignes sont nécessaires (reçu : {len(df)}).")
    if len(df) > 100_000:
        raise DataValidationError("Pour cette démo, 100 000 lignes maximum sont acceptées.")
    data = df.loc[:, REQUIRED_COLUMNS].copy()
    for col in NUMERIC_FEATURES + (TARGET,):
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].astype("string").str.strip().replace("", pd.NA)
        if data[col].notna().sum() == 0:
            raise DataValidationError(f"La colonne {col} ne contient aucune valeur exploitable.")
        data[col] = data[col].astype(object)
        data[col] = data[col].where(pd.notna(data[col]), np.nan)
    for col in NUMERIC_FEATURES:
        if data[col].notna().sum() == 0:
            raise DataValidationError(f"La colonne {col} ne contient aucune valeur numérique.")
        if col in {"area_m2", "bedrooms", "bathrooms", "age_years", "floor", "distance_center_km"}:
            if (data[col].dropna() < (0.001 if col == "area_m2" else 0)).any():
                raise DataValidationError(f"Valeurs négatives ou nulles non permises pour {col}.")
    if data[TARGET].isna().any():
        raise DataValidationError("La cible price_tnd doit être entièrement renseignée et numérique.")
    if (data[TARGET] <= 0).any():
        raise DataValidationError("Le prix doit être strictement positif.")
    if data[TARGET].nunique() < 3:
        raise DataValidationError("La cible price_tnd doit contenir au moins 3 valeurs distinctes.")
    return data.reset_index(drop=True)


def quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Table summarizing missing data (for user-facing transparency)."""
    return pd.DataFrame({
        "Colonne": df.columns,
        "Manquantes": df.isna().sum().values,
        "Taux (%)": (df.isna().mean().values * 100).round(1),
    })
