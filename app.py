import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ===============================
# Load models and scalers
# ===============================
mlp_nsf = joblib.load("mlp_nsf_model.pkl")
scaler_nsf = joblib.load("scaler_nsf.pkl")

mlp_ccme = joblib.load("mlp_ccme_model.pkl")
scaler_ccme = joblib.load("scaler_ccme.pkl")

# ===============================
# Streamlit App Layout
# ===============================
st.title("💧 Water Quality Index Predictor")
st.write("Predict NSF WQI and CCME WQI based on water quality parameters.")

st.header("Enter Water Quality Parameters:")

# Input fields
NO3 = st.number_input("Nitrate (NO₃⁻, mg/L)", min_value=0.0, value=10.0)
COD = st.number_input("Chemical Oxygen Demand (COD, mg/L)", min_value=0.0, value=20.0)
FC = st.number_input("Fecal Coliform (FC, CFU/100mL)", min_value=0.0, value=50.0)
BOD = st.number_input("Biochemical Oxygen Demand (BOD, mg/L)", min_value=0.0, value=5.0)
TDS = st.number_input("Total Dissolved Solids (TDS, mg/L)", min_value=0.0, value=500.0)
PO4 = st.number_input("Phosphate (PO₄³⁻, mg/L)", min_value=0.0, value=1.0)

# ===============================
# Predict Button
# ===============================
if st.button("Predict WQI"):
    # Prepare data for NSF
    X_nsf_input = np.array([[NO3, COD, FC, BOD, TDS]])
    X_nsf_scaled = scaler_nsf.transform(X_nsf_input)
    nsf_pred = mlp_nsf.predict(X_nsf_scaled)[0]

    # Prepare data for CCME
    X_ccme_input = np.array([[COD, FC, BOD, PO4, NO3]])
    X_ccme_scaled = scaler_ccme.transform(X_ccme_input)
    ccme_pred = mlp_ccme.predict(X_ccme_scaled)[0]

    # Display predictions
    st.subheader("Predicted Water Quality Index")
    st.write(f"**NSF WQI:** {nsf_pred:.2f}")
    st.write(f"**CCME WQI:** {ccme_pred:.2f}")

    # Interpretation
    def interpret_nsf(value):
        if value >= 95: return "Excellent"
        elif value >= 80: return "Good"
        elif value >= 65: return "Fair"
        elif value >= 45: return "Marginal"
        else: return "Poor"

    def interpret_ccme(value):
        if value >= 95: return "Excellent"
        elif value >= 80: return "Good"
        elif value >= 60: return "Fair"
        elif value >= 45: return "Marginal"
        else: return "Poor"

    st.write(f"**NSF WQI Category:** {interpret_nsf(nsf_pred)}")
    st.write(f"**CCME WQI Category:** {interpret_ccme(ccme_pred)}")
