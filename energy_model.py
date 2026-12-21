"""Shared feature definitions and data loading for the energy model.

Kept free of Streamlit imports so training, the app, and the tests all use
exactly the same feature order and dataset location.
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Canonical dataset location. The legacy filename is still recognised so an
# older checkout (before the rename) keeps working.
DATA_PATH = BASE_DIR / "data" / "global-data-on-sustainable-energy.csv"
LEGACY_DATA_PATH = BASE_DIR / "global-data-on-sustainable-energy (1)(4).csv"

MODEL_PATH = BASE_DIR / "models" / "energy_consumption_model.pkl"

FEATURES = [
    "gdp_per_capita",
    "Access to electricity (% of population)",
    "Access to clean fuels for cooking",
    "Electricity from fossil fuels (TWh)",
    "Electricity from nuclear (TWh)",
    "Electricity from renewables (TWh)",
]

TARGET = "Primary energy consumption per capita (kWh/person)"


def resolve_data_path() -> Path:
    """Return the dataset path, preferring the renamed file."""
    if DATA_PATH.exists():
        return DATA_PATH
    if LEGACY_DATA_PATH.exists():
        return LEGACY_DATA_PATH
    raise FileNotFoundError(
        f"Dataset not found. Expected it at {DATA_PATH} "
        f"(or the legacy name {LEGACY_DATA_PATH.name} in the repo root)."
    )


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the Global Data on Sustainable Energy dataset."""
    df = pd.read_csv(path or resolve_data_path())
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def build_input_frame(values: dict) -> pd.DataFrame:
    """Build a one-row feature frame in training order from named values."""
    missing = [f for f in FEATURES if f not in values]
    if missing:
        raise ValueError(f"Missing input values for: {missing}")
    return pd.DataFrame({feature: [float(values[feature])] for feature in FEATURES})
