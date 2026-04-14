import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset (IMPORTANT FIX)
data = pd.read_csv("data/cyber.csv", header=None)

print("Dataset loaded:", data.shape)

# Split features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Convert categorical data to numeric
X = pd.get_dummies(X)

# Ensure column names are strings
X.columns = X.columns.astype(str)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n===== RESULTS =====")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model + columns
joblib.dump(model, "models/cyber_model.pkl")
joblib.dump(X.columns, "models/columns.pkl")

print("\n✅ Model + Columns saved successfully!")