"""Streamlit app: predict primary energy consumption per capita.

Run `python train.py` first to generate the model artifact, then:
    streamlit run script.py
"""

import joblib
import streamlit as st

from energy_model import FEATURES, MODEL_PATH, build_input_frame

st.set_page_config(page_title="Energy Consumption Prediction", page_icon="⚡")
st.title("⚡ Energy Consumption Prediction")
st.markdown(
    "Predict **primary energy consumption per capita (kWh/person)** from "
    "country-level indicators, using a Random Forest model trained on the "
    "Global Data on Sustainable Energy dataset (2000–2020). "
    "The defaults below are India's 2019 values from that dataset — "
    "change them and press Predict."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Model file not found at `models/energy_consumption_model.pkl`. "
        "Train it first by running `python train.py` from the repo root, "
        "then restart this app."
    )
    st.stop()

model = load_model()

# Defaults: India, 2019, from the training dataset.
values = {}
values["gdp_per_capita"] = st.number_input(
    "GDP per capita (US $)", min_value=0.0, value=2100.75, format="%.2f"
)
values["Access to electricity (% of population)"] = st.number_input(
    "Access to electricity (% of population)",
    min_value=0.0,
    max_value=100.0,
    value=97.31,
    format="%.2f",
)
values["Access to clean fuels for cooking"] = st.number_input(
    "Access to clean fuels for cooking (% of population)",
    min_value=0.0,
    max_value=100.0,
    value=63.9,
    format="%.1f",
)
values["Electricity from fossil fuels (TWh)"] = st.number_input(
    "Electricity from fossil fuels (TWh)",
    min_value=0.0,
    value=1273.59,
    format="%.2f",
)
values["Electricity from nuclear (TWh)"] = st.number_input(
    "Electricity from nuclear (TWh)", min_value=0.0, value=45.16, format="%.2f"
)
values["Electricity from renewables (TWh)"] = st.number_input(
    "Electricity from renewables (TWh)",
    min_value=0.0,
    value=303.16,
    format="%.2f",
)

if st.button("Predict Energy Consumption", type="primary"):
    # The saved pipeline includes the imputer fitted during training, so raw
    # feature values go straight in — no separate scaling step.
    input_data = build_input_frame({feature: values[feature] for feature in FEATURES})
    prediction = model.predict(input_data)[0]
    st.success(
        f"Predicted primary energy consumption: **{prediction:,.0f} kWh/person**"
    )
    st.caption(
        "Demo prediction from a model with held-out R² ≈ 0.94 on 2000–2020 "
        "country data. It is an estimate for exploration, not an official "
        "forecast."
    )
