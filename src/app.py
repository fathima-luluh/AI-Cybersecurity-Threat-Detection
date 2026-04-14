import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model + feature columns
model = joblib.load("models/cyber_model.pkl")
columns = joblib.load("models/columns.pkl")

st.set_page_config(page_title="Cybersecurity AI System", layout="centered")

st.title("🛡 AI-Powered Cybersecurity Threat Detection")

st.write("Detect network intrusions using Machine Learning")

st.subheader("Simulation Mode")

# Generate random input
if st.button("Run Simulation"):
    sample = np.random.rand(len(columns))

    # Convert to dataframe with correct column names
    sample_df = pd.DataFrame([sample], columns=columns)

    prediction = model.predict(sample_df)

    if prediction[0] == "normal":
        st.success("✅ NORMAL TRAFFIC")
    else:
        st.error("🚨 THREAT DETECTED")

joblib.dump(model, "models/cyber_model.pkl")


print("Model + Columns saved successfully!")