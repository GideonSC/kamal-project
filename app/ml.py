import os
import hashlib
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROPERTY_TYPES = ["Apartment", "House", "Villa", "Townhouse", "Condo"]
AREA_CLASSES = ["Emerging", "Suburban", "Mainland", "Urban Core", "GRA/Highbrow", "Prime"]
LOCATION_TIERS = AREA_CLASSES
CITIES = [
    "Lagos",
    "Abuja",
    "Port Harcourt",
    "Ibadan",
    "Kano",
    "Enugu",
    "Benin City",
    "Kaduna",
    "Owerri",
    "Uyo",
    "Abeokuta",
    "Ilorin",
    "Asaba",
    "Warri",
    "Onitsha",
    "Maiduguri",
    "Calabar",
    "Akure",
    "Sokoto",
    "Jos",
]
CURRENT_MODEL_VERSION = "v4"

# Calibration anchors derived from recent public Nigerian market examples:
# - A 2 bedroom flat in Ogba, Ikeja, Lagos listed at ₦2.5m
# - Cheap Abuja properties listed from about ₦1.3m to ₦2.8m
# - Lagos 2-bed market reports showing much higher medians for standard/prime stock
MARKET_FLOORS = {
    "Apartment": {"Emerging": 2_500_000, "Suburban": 8_000_000, "Mainland": 25_000_000, "Urban Core": 60_000_000, "GRA/Highbrow": 100_000_000, "Prime": 150_000_000},
    "Condo": {"Emerging": 2_500_000, "Suburban": 8_000_000, "Mainland": 25_000_000, "Urban Core": 60_000_000, "GRA/Highbrow": 100_000_000, "Prime": 150_000_000},
    "Townhouse": {"Emerging": 3_500_000, "Suburban": 12_000_000, "Mainland": 30_000_000, "Urban Core": 75_000_000, "GRA/Highbrow": 120_000_000, "Prime": 180_000_000},
    "House": {"Emerging": 5_000_000, "Suburban": 20_000_000, "Mainland": 40_000_000, "Urban Core": 95_000_000, "GRA/Highbrow": 150_000_000, "Prime": 220_000_000},
    "Villa": {"Emerging": 8_000_000, "Suburban": 35_000_000, "Mainland": 60_000_000, "Urban Core": 140_000_000, "GRA/Highbrow": 200_000_000, "Prime": 300_000_000},
}

TYPE_MULTIPLIERS = {
    "Apartment": 1.00,
    "Condo": 0.95,
    "Townhouse": 1.10,
    "House": 1.20,
    "Villa": 1.35,
}

TIER_MULTIPLIERS = {
    "Emerging": 1.00,
    "Suburban": 1.08,
    "Mainland": 1.18,
    "Urban Core": 1.32,
    "GRA/Highbrow": 1.50,
    "Prime": 1.70,
}


@dataclass
class ValuationInput:
    area_sqft: float
    bedrooms: int
    bathrooms: float
    year_built: int
    property_type: str
    city: str
    location_tier: str


def _generate_training_data(rows: int = 1200):
    rng = np.random.default_rng(42)
    current_year = 2026

    area_sqft = rng.integers(450, 6000, size=rows).astype(float)
    bedrooms = rng.integers(1, 8, size=rows).astype(float)
    bathrooms = np.round(rng.uniform(1, 6, size=rows), 1)
    year_built = rng.integers(1960, current_year + 1, size=rows).astype(float)
    property_type = rng.choice(PROPERTY_TYPES, size=rows)
    city = rng.choice(CITIES, size=rows)
    location_tier = rng.choice(
        LOCATION_TIERS,
        size=rows,
        p=[0.10, 0.16, 0.26, 0.20, 0.18, 0.10],
    )

    type_factor_map = {
        "Apartment": 0.94,
        "House": 1.0,
        "Villa": 1.35,
        "Townhouse": 1.12,
        "Condo": 0.9,
    }
    city_factor_map = {
        "Lagos": 1.55,
        "Abuja": 1.48,
        "Port Harcourt": 1.30,
        "Ibadan": 1.05,
        "Kano": 1.00,
        "Enugu": 1.08,
        "Benin City": 1.08,
        "Kaduna": 1.02,
        "Owerri": 1.04,
        "Uyo": 1.06,
        "Abeokuta": 1.01,
        "Ilorin": 1.00,
        "Asaba": 1.07,
        "Warri": 1.10,
        "Onitsha": 1.12,
        "Maiduguri": 0.92,
        "Calabar": 1.03,
        "Akure": 0.99,
        "Sokoto": 0.93,
        "Jos": 0.97,
    }
    tier_factor_map = {
        "Emerging": 0.88,
        "Suburban": 0.98,
        "Mainland": 1.08,
        "Urban Core": 1.20,
        "GRA/Highbrow": 1.35,
        "Prime": 1.55,
    }

    type_factor = np.array([type_factor_map[value] for value in property_type], dtype=float)
    city_factor = np.array([city_factor_map[value] for value in city], dtype=float)
    tier_factor = np.array([tier_factor_map[value] for value in location_tier], dtype=float)

    age = current_year - year_built
    base_price = (
        area_sqft * 2200
        + bedrooms * 120000
        + bathrooms * 180000
        + np.maximum(0, 35 - age) * 15000
    )
    noise = rng.normal(0, 250000, size=rows)
    price = base_price * type_factor * city_factor * tier_factor + noise
    price = np.maximum(price, 450000)

    features = np.column_stack(
        [
            area_sqft,
            bedrooms,
            bathrooms,
            year_built,
            property_type,
            city,
            location_tier,
        ]
    ).astype(object)
    return features, price


def train_and_save_model(model_path: str):
    X, y = _generate_training_data()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", [0, 1, 2, 3]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [4, 5, 6],
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=240,
                random_state=42,
                min_samples_leaf=2,
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }

    artifact = {
        "model": model,
        "metrics": metrics,
        "version": CURRENT_MODEL_VERSION,
    }
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


def load_model(model_path: str):
    if os.path.exists(model_path):
        try:
            artifact = joblib.load(model_path)
            if artifact.get("version") == CURRENT_MODEL_VERSION and "model" in artifact:
                return artifact
        except Exception:
            pass
    return train_and_save_model(model_path)


def predict_price(model_artifact, valuation_input: ValuationInput) -> float:
    model = model_artifact["model"]
    input_row = np.array(
        [
            [
                valuation_input.area_sqft,
                valuation_input.bedrooms,
                valuation_input.bathrooms,
                valuation_input.year_built,
                valuation_input.property_type,
                valuation_input.city,
                valuation_input.location_tier,
            ]
        ],
        dtype=object,
    )
    raw_value = float(model.predict(input_row)[0])
    type_multiplier = TYPE_MULTIPLIERS.get(valuation_input.property_type, 1.0)
    tier_multiplier = TIER_MULTIPLIERS.get(valuation_input.location_tier, 1.0)
    city_multiplier = {
        "Lagos": 1.25,
        "Abuja": 1.20,
        "Port Harcourt": 1.10,
        "Ibadan": 1.00,
        "Kano": 0.98,
        "Enugu": 1.02,
        "Benin City": 1.02,
        "Kaduna": 0.99,
        "Owerri": 1.00,
        "Uyo": 1.01,
        "Abeokuta": 0.98,
        "Ilorin": 0.98,
        "Asaba": 1.01,
        "Warri": 1.03,
        "Onitsha": 1.04,
        "Maiduguri": 0.95,
        "Calabar": 0.99,
        "Akure": 0.97,
        "Sokoto": 0.94,
        "Jos": 0.96,
    }.get(valuation_input.city, 1.0)
    market_adjusted = raw_value * type_multiplier * tier_multiplier * city_multiplier
    floor = MARKET_FLOORS.get(valuation_input.property_type, {}).get(
        valuation_input.location_tier,
        2_500_000,
    )
    calibrated = max(market_adjusted, floor)

    # Add a small deterministic market spread so the result does not land on
    # overly neat round numbers while remaining stable for the same input.
    signature = "|".join(
        [
            valuation_input.city,
            valuation_input.location_tier,
            valuation_input.property_type,
            str(int(round(valuation_input.area_sqft))),
            str(valuation_input.bedrooms),
            f"{valuation_input.bathrooms:.1f}",
            str(valuation_input.year_built),
        ]
    )
    digest = hashlib.sha256(signature.encode("utf-8")).digest()
    spread = int.from_bytes(digest[:2], "big") / 65535.0
    spread_factor = 0.975 + (spread * 0.06)
    adjusted = calibrated * spread_factor

    # Round to the nearest 1,000 naira so values feel market-like.
    return round(adjusted / 1_000) * 1_000
