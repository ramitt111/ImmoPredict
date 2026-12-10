"""Single source of truth for the dataset schema and project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_CSV = ROOT / "data" / "tunisia_housing_SYNTHETIC.csv"
TARGET = "price_tnd"
NUMERIC_FEATURES = (
    "area_m2", "bedrooms", "bathrooms", "age_years", "floor", "distance_center_km"
)
CATEGORICAL_FEATURES = ("city", "property_type", "parking", "elevator")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURES + (TARGET,)
CITIES = (
    "Tunis", "La Marsa", "Ariana", "Sousse", "Sfax", "Hammamet", "Nabeul", "Monastir"
)
PROPERTY_TYPES = ("Appartement", "Maison", "Villa")
CITY_PREMIUM = {
    "Tunis": 95000, "La Marsa": 180000, "Ariana": 58000, "Sousse": 72000,
    "Sfax": 32000, "Hammamet": 125000, "Nabeul": 48000, "Monastir": 58000,
}
FRENCH_LABELS = {
    "area_m2": "Surface (m²)", "bedrooms": "Chambres", "bathrooms": "Salles de bain",
    "age_years": "Âge du logement (ans)", "floor": "Étage",
    "distance_center_km": "Distance du centre (km)", "city": "Ville",
    "property_type": "Type de logement", "parking": "Parking", "elevator": "Ascenseur",
    "price_tnd": "Prix (TND)",
}
