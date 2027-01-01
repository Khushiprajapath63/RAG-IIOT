
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("processed/cleaned_dataset.csv")

unknown = ["MITM", "Fingerprinting"]
known_df = df[~df["Attack_type"].isin(unknown)].copy()

# Use up to 4000 records per class
sample_df = (
    known_df.groupby("Attack_type", group_keys=False)
    .sample(n=4000, replace=False, random_state=42)
    .reset_index(drop=True)
)

X = sample_df.drop(columns=["Attack_label", "Attack_type"])
y = sample_df["Attack_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    cache_size=1000
)

print("Training RBF SVM...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm_rbf_model.pkl")
joblib.dump(scaler, "models/svm_rbf_scaler.pkl")

print("RBF SVM saved successfully!")
