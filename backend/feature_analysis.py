
import pandas as pd
import joblib
import numpy as np

from sklearn.feature_selection import mutual_info_classif

df = pd.read_csv("processed/cleaned_dataset.csv")

unknown = ["MITM", "Fingerprinting"]
df = df[~df["Attack_type"].isin(unknown)]

# Sample data for faster analysis
df = (
    df.groupby("Attack_type", group_keys=False)
    .sample(n=2000, random_state=42)
    .reset_index(drop=True)
)

X = df.drop(columns=["Attack_label", "Attack_type"])
y = df["Attack_type"]

# Calculate feature importance
scores = mutual_info_classif(
    X, y,
    random_state=42,
    n_neighbors=3
)

results = pd.DataFrame({
    "Feature": X.columns,
    "Importance": scores
}).sort_values("Importance", ascending=False)

print("\nTop 20 Features:")
print(results.head(20).to_string(index=False))

results.to_csv("processed/feature_importance.csv", index=False)

print("\nSaved to processed/feature_importance.csv")
