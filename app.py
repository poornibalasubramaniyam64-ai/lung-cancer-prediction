import streamlit as st
import pandas as pd
import joblib

st.title("🫁 Lung Cancer Prediction App")

# Load model
model = joblib.load("lung_cancer_model.pkl")

# User input
age = st.number_input("Enter Age", 20, 100)
smoking = st.selectbox("Do you smoke?", ["Yes", "No"])
coughing = st.selectbox("Do you have chronic coughing?", ["Yes", "No"])

if st.button("Predict"):
    data = [[age, 1 if smoking == "Yes" else 0, 1 if coughing == "Yes" else 0]]
    result = model.predict(data)[0]
    if result == 1:
        st.error("⚠️ High risk of Lung Cancer")
    else:
        st.success("✅ Low risk of Lung Cancer")
