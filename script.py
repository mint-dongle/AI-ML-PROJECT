#importing necessarry libraries
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# load the trained model and scaler
model = joblib.load('energy_consumption_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title('Energy Consumption Forcasting App')
st.markdown('Enter the required details to predict the energy consumption')

# user inputs
gdp_input = st.number_input('Enter the GDP value', min_value=0.0, format="%.4f")
electricity_input = st.number_input('Enter the Access to electricity (% of population);', min_value=0.0, format="%.2f")
clean_fuels_input = st.number_input('Enter the Access to clean fuels for cooking:', min_value=0.0, format="%.1f")
fossil_fuel_input = st.number_input('Enter the Electricity from fossil fuels (TWh):', min_value=0.0, format="%.2f")
nuclear_input = st.number_input('Enter the Electricity from nuclear (TWh):', min_value=0.0, format="%.2f")
renewables_input = st.number_input('Enter the Electricity from renewables (TWh):', min_value=0.0, format="%.2f")

if st.button('Predict Energy Consumption'):
    input_data = pd.DataFrame({
        'gdp_per_capita': [gdp_input],
        'Access to electricity (% of population)': [electricity_input],
        'Access to clean fuels for cooking': [clean_fuels_input],
        'Electricity from fossil fuels (TWh)': [fossil_fuel_input],
        'Electricity from nuclear (TWh)': [nuclear_input],
        'Electricity from renewables (TWh)': [renewables_input]
    })

    # scale the input data
    input_data_scaled = scaler.transform(input_data)

    # make prediction
    prediction = model.predict(input_data_scaled)

    st.success(f'The predicted Energy Consumption is: {prediction[0]:.4f} kWh')