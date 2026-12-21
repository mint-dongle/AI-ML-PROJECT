# Energy Consumption Prediction

A machine-learning app that predicts a country's **primary energy
consumption per capita (kWh/person)** from six country-level indicators,
using a tuned Random Forest regressor served through a Streamlit UI.

It was built as an AICTE project on the Global Data on Sustainable Energy
dataset: exploratory analysis and model comparison in a notebook, then a
small interactive app so anyone can try the model with their own inputs.

## Screenshots

![Streamlit app with sample inputs and a prediction](docs/screenshots/energy-app.svg)

*Demo screenshot: the app running locally with India's 2019 values from the
dataset as inputs (actual 2019 consumption: 6,732 kWh/person).*

## Tech stack

- **Python** with **scikit-learn** (Linear Regression, Random Forest,
  `GridSearchCV`, mean imputation, pipelines)
- **pandas** / **NumPy** for data handling, **Matplotlib** for EDA plots
- **Streamlit** for the interactive prediction app
- **joblib** for saving the trained model pipeline

## Data

[Global Data on Sustainable Energy (2000–2020)](https://www.kaggle.com/datasets/anshtanwar/global-data-on-sustainable-energy/data),
included in this repo at `data/global-data-on-sustainable-energy.csv`:
3,649 rows covering 176 countries/entities from 2000 to 2020.

**Target:** `Primary energy consumption per capita (kWh/person)`

**Features used (6):**

| Feature | Meaning |
|---|---|
| `gdp_per_capita` | GDP per capita (US $) |
| `Access to electricity (% of population)` | Share of population with electricity access |
| `Access to clean fuels for cooking` | Share of population with clean cooking fuels (%) |
| `Electricity from fossil fuels (TWh)` | Fossil-fuel electricity generation |
| `Electricity from nuclear (TWh)` | Nuclear electricity generation |
| `Electricity from renewables (TWh)` | Renewable electricity generation |

Missing feature values (e.g. 282 missing GDP values) are filled with the
training-set mean via `SimpleImputer`, fitted on the training split only.

## Approach

1. **EDA** in [`Energy_Consumption.ipynb`](Energy_Consumption.ipynb) —
   distributions, missing values, and feature selection.
2. **Split:** 80/20 train/test split (`random_state=42`), so all reported
   metrics are on held-out data the model never saw in training.
3. **Baseline:** Linear Regression on mean-imputed features.
4. **Tuned model:** Random Forest tuned with `GridSearchCV` (3-fold CV,
   scoring = R²) over `n_estimators` ∈ {100, 200}, `max_depth` ∈ {10, 20},
   `min_samples_split` ∈ {2, 5}, `min_samples_leaf` ∈ {1, 2}.
   Best parameters: `n_estimators=200`, `max_depth=20`,
   `min_samples_split=2`, `min_samples_leaf=1`.
5. **Serving:** the imputer and model are saved as one scikit-learn
   `Pipeline` (`train.py`), so the Streamlit app feeds raw inputs straight
   to the same preprocessing used in training.

## Results (held-out test set, 730 rows)

| Model | R² | RMSE (kWh/person) | MAE (kWh/person) |
|---|---|---|---|
| Linear Regression (baseline) | 0.470 | 24,795 | 14,376 |
| **Random Forest (GridSearchCV-tuned)** | **0.939** | **8,390** | **3,326** |

R² is the share of variance explained on held-out data — it is not a
classification "accuracy". Tuning the Random Forest roughly tripled the
explained variance over the linear baseline and cut RMSE by about two-thirds.
Metrics reproduce by running `python train.py` (it also writes
`models/metrics.json`).

## Setup and run

```bash
git clone https://github.com/mint-dongle/AI-ML-PROJECT.git
cd AI-ML-PROJECT
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                  # trains, evaluates, saves models/energy_consumption_model.pkl
streamlit run script.py          # opens the prediction app
```

`python train.py --quick` skips the grid search and trains directly with
the best hyperparameters above. The trained model file (~50–70 MB) is not
committed to Git; `train.py` regenerates it from the included dataset, and
the app shows a clear message if it is missing.

Run the tests with:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
├── Energy_Consumption.ipynb          # EDA + model comparison notebook
├── train.py                          # reproducible training + evaluation
├── script.py                         # Streamlit prediction app
├── energy_model.py                   # shared features, paths, data loading
├── data/
│   └── global-data-on-sustainable-energy.csv
├── tests/test_energy_model.py
├── requirements.txt
└── docs/screenshots/
```

## Limitations

- **Country-level, 2000–2020 data.** Predictions for a single household,
  city, or post-2020 conditions are outside what the model learned.
- **Random train/test split.** Rows from the same country appear in both
  splits (different years), so R² = 0.939 is optimistic for forecasting a
  truly unseen country or future year; a time-based or country-based split
  would be a stricter test.
- **Generation features are totals (TWh), not per capita**, so large
  countries dominate those inputs; per-capita normalisation could help.
- **Mean imputation** is simple; missingness in GDP/financial features is
  probably not random.
- The model is correlational — it estimates consumption from associated
  indicators, it does not explain or forecast policy changes.

## Future work

- Time-based validation (train ≤2015, test >2015) and per-country error
  analysis
- Gradient boosting (XGBoost/LightGBM) comparison and feature-importance /
  SHAP analysis
- More features from the dataset (renewable share, energy intensity,
  CO₂ emissions) with proper handling of leakage-prone columns
- Deploy the Streamlit app (e.g. Streamlit Community Cloud) with a
  compressed model artifact
