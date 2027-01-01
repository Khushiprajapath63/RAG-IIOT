
import pandas as pd
import pickle

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

with open("models/vae_features.pkl", "rb") as f:
    features = pickle.load(f)

print("\n===== ZERO-VALUE FEATURE ANALYSIS =====")

results = []

for col in features:
    zero_pct = (df[col] == 0).mean() * 100
    unique = df[col].nunique()

    results.append({
        "Feature": col,
        "Zero_Percentage": round(zero_pct, 2),
        "Unique_Values": unique
    })

result = pd.DataFrame(results)
result = result.sort_values(
    "Zero_Percentage", ascending=False
)

print(result.to_string(index=False))

result.to_csv(
    "processed/sparse_feature_analysis.csv",
    index=False
)

print("\nSaved sparse_feature_analysis.csv")
