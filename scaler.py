import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load your dataset (update filename if needed)
df = pd.read_csv("global-data-on-sustainable-energy (1)(4).csv")

# 2. Define features (X) and target (y)
# Replace 'EnergyConsumption' with your actual target column name
X = df[['gdp_per_capita', 'Access to electricity (% of population)', 'Access to clean fuels for cooking','Electricity from fossil fuels (TWh)','Electricity from nuclear (TWh)','Electricity from renewables (TWh)']]
Y = df['Primary energy consumption per capita (kWh/person)']

# 3. Split into train & test (scaler must fit only on train to avoid data leakage)
X_Train, X_Test, Y_Train, Y_Test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Impute missing values using the mean strategy
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X_Train_imputed = imputer.fit_transform(X_Train)
X_Test_imputed = imputer.transform(X_Test)


# 4. Create and fit scaler on training features
scaler = StandardScaler()
scaler.fit(X_Train_imputed)

# 5. Save the scaler for later use in your Streamlit app
joblib.dump(scaler, "scaler.pkl")

print("✅ Scaler trained on training data and saved as scaler.pkl")
