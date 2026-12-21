"""Cheap sanity tests: dataset shape, feature order, and a tiny pipeline fit."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from energy_model import FEATURES, TARGET, build_input_frame, load_dataset


def test_dataset_loads_with_expected_columns():
    df = load_dataset()
    assert len(df) == 3649
    for column in FEATURES + [TARGET]:
        assert column in df.columns
    assert df[TARGET].notna().all()


def test_build_input_frame_uses_training_feature_order():
    values = {feature: 1.0 for feature in reversed(FEATURES)}
    frame = build_input_frame(values)
    assert list(frame.columns) == FEATURES
    assert frame.shape == (1, len(FEATURES))


def test_small_pipeline_fits_and_predicts_finite_value():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    df = load_dataset().head(400)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("model", RandomForestRegressor(n_estimators=5, random_state=42)),
        ]
    )
    pipeline.fit(df[FEATURES], df[TARGET])
    prediction = pipeline.predict(build_input_frame({f: 10.0 for f in FEATURES}))[0]
    assert math.isfinite(prediction)
