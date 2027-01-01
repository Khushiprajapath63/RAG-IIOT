import pandas as pd

path = "datasets/Edge-IIOTset/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"

df = pd.read_csv(path, low_memory=False)

X = df.drop(columns=["Attack_label", "Attack_type"])

numeric = X.apply(pd.to_numeric, errors="coerce")

usable = numeric.columns[
    (numeric.notna().mean() >= 0.95) &
    (numeric.nunique(dropna=True) > 1)
]

print("Usable numerical features:", len(usable))
print("\nFeature names:")
print(usable.tolist())