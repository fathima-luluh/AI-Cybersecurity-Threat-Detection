import pandas as pd
import joblib
import numpy as np

# Load trained model
model = joblib.load("models/cyber_model.pkl")

print("🔥 Cybersecurity Threat Detection System Ready")

# Simulated input (you can change values)
# These represent network features
sample = np.random.rand(43).reshape(1, -1)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("🚨 THREAT DETECTED: Malicious Activity")
else:
    print("✅ NORMAL TRAFFIC")