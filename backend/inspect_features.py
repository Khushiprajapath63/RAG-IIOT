
import pandas as pd
import numpy as np

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

with open("models/vae_features.pkl", "rb") as f:
    import pickle
    features = pickle.load(f)

print("\n===== FEATURE DISTRIBUTION ANALYSIS =====")

for col in features:
    values = pd.to_numeric(
        df[col], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(values) == 0:
        continue

    q50 = values.quantile(0.50)
    q95 = values.quantile(0.95)
    q99 = values.quantile(0.99)
    maximum = values.max()

    ratio = (
        abs(maximum) / max(abs(q99), 1e-9)
    )

    print(
        f"{col:30} "
        f"median={q50:.4g} "
        f"95%={q95:.4g} "
        f"99%={q99:.4g} "
        f"max={maximum:.4g} "
        f"ratio={ratio:.2f}"
    )
