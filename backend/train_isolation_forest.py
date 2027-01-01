
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

print("Training Isolation Forest...")

# Load dataset
df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

# Hold out unknown attacks
unknown_types = ["MITM", "Fingerprinting"]

normal_df = df[
    df["Attack_type"] == "Normal"
].copy()

known_df = df[
    ~df["Attack_type"].isin(unknown_types + ["Normal"])
].copy()

# Select numeric features
excluded = [
    "Attack_label",
    "Attack_type"
]

features = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in excluded
]

# Clean normal data
X_normal = normal_df[features].copy()

X_normal = X_normal.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

# Remove constant features
features = [
    col for col in features
    if X_normal[col].nunique() > 1
]

X_normal = X_normal[features]

# Split normal data
X_train, X_temp = train_test_split(
    X_normal,
    test_size=0.40,
    random_state=42
)

X_cal, X_test = train_test_split(
    X_temp,
    test_size=0.50,
    random_state=42
)

# Scale
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_cal_scaled = scaler.transform(X_cal)
X_test_scaled = scaler.transform(X_test)

# Train model only on normal traffic
model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled)

# Isolation Forest decision scores
# Lower scores indicate more anomalous traffic
cal_scores = model.decision_function(
    X_cal_scaled
)

# Calibrate threshold using normal calibration data
threshold = np.quantile(
    cal_scores,
    0.025
)

# Save model and artifacts
joblib.dump(
    model,
    "models/isolation_forest_model.pkl"
)

joblib.dump(
    scaler,
    "models/isolation_forest_scaler.pkl"
)

joblib.dump(
    features,
    "models/isolation_forest_features.pkl"
)

np.save(
    "processed/isolation_forest_threshold.npy",
    threshold
)

np.save(
    "processed/isolation_forest_normal_test_scores.npy",
    model.decision_function(X_test_scaled)
)

print("\n===== ISOLATION FOREST TRAINING =====")
print("Training samples:", len(X_train))
print("Calibration samples:", len(X_cal))
print("Normal test samples:", len(X_test))
print("Features:", len(features))
print(f"Threshold: {threshold:.6f}")

print("\nSaved Isolation Forest model successfully!")
