"""Train the energy-consumption model and save it for the Streamlit app.

Reproduces the notebook workflow (`Energy_Consumption.ipynb`):
mean imputation fitted on the training split only, a Linear Regression
baseline, and a Random Forest tuned with GridSearchCV, all evaluated on a
held-out 20% test split (random_state=42).

The saved artifact is a single scikit-learn Pipeline (imputer + model), so
the app feeds it raw feature values. This fixes the old setup, where the
notebook model was trained on unscaled data but `script.py` scaled inputs
with a separately fitted scaler before predicting.

Usage:
    python train.py            # full GridSearchCV tuning, then save
    python train.py --quick    # skip the search, use the notebook's best params
"""

import argparse
import json

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from energy_model import FEATURES, MODEL_PATH, TARGET, load_dataset

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

# Best hyperparameters found by GridSearchCV in the notebook.
BEST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}


def evaluate(name, y_true, y_pred):
    metrics = {
        "model": name,
        "r2": r2_score(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "mae": mean_absolute_error(y_true, y_pred),
    }
    print(
        f"{name}: R2={metrics['r2']:.4f}  "
        f"RMSE={metrics['rmse']:,.0f} kWh/person  "
        f"MAE={metrics['mae']:,.0f} kWh/person"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="skip GridSearchCV and use the notebook's best hyperparameters",
    )
    args = parser.parse_args()

    df = load_dataset()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Dataset: {len(df)} rows | train {len(X_train)} | test {len(X_test)}")

    results = []

    baseline = Pipeline(
        [("imputer", SimpleImputer(strategy="mean")), ("model", LinearRegression())]
    )
    baseline.fit(X_train, y_train)
    results.append(evaluate("Linear Regression (baseline)", y_test, baseline.predict(X_test)))

    if args.quick:
        best_params = BEST_PARAMS
        tuned = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                (
                    "model",
                    RandomForestRegressor(random_state=42, n_jobs=-1, **BEST_PARAMS),
                ),
            ]
        )
        tuned.fit(X_train, y_train)
    else:
        search = GridSearchCV(
            estimator=RandomForestRegressor(random_state=42),
            param_grid=PARAM_GRID,
            cv=3,
            n_jobs=-1,
            scoring="r2",
        )
        imputer = SimpleImputer(strategy="mean")
        search.fit(imputer.fit_transform(X_train), y_train)
        best_params = search.best_params_
        print(f"Best hyperparameters: {best_params}")
        tuned = Pipeline([("imputer", imputer), ("model", search.best_estimator_)])

    results.append(
        evaluate("Random Forest (tuned)", y_test, tuned.predict(X_test))
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned, MODEL_PATH)
    metrics_path = MODEL_PATH.parent / "metrics.json"
    metrics_path.write_text(
        json.dumps({"best_params": best_params, "results": results}, indent=2)
    )
    print(f"Saved model pipeline to {MODEL_PATH}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
