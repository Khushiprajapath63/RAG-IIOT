import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

path = "datasets/Edge-IIOTset/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"

df = pd.read_csv(path, low_memory=False)

X = df.drop(columns=["Attack_label", "Attack_type"])
X = X.apply(pd.to_numeric, errors="coerce")

features = X.columns[
    (X.notna().mean() >= 0.95) &
    (X.nunique(dropna=True) > 1)
].tolist()

X = X[features].fillna(0)

os.makedirs("processed", exist_ok=True)

X["Attack_label"] = df["Attack_label"]
X["Attack_type"] = df["Attack_type"]

X.to_csv("processed/cleaned_dataset.csv", index=False)

joblib.dump(features, "processed/features.pkl")

print("Preparation complete!")
print("Rows:", len(X))
print("Features:", len(features))
print("Saved to processed/cleaned_dataset.csv")