import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("processed/cleaned_dataset.csv")

# Hold out two attack types for unknown-attack testing
unknown = ["MITM", "Fingerprinting"]

known_df = df[~df["Attack_type"].isin(unknown)].copy()

sample_df = known_df.groupby("Attack_type", group_keys=False).apply(
    lambda x: x.sample(n=min(len(x), 2000), random_state=42)
).reset_index(drop=True)

X = sample_df.drop(columns=["Attack_label", "Attack_type"])
y = sample_df["Attack_type"]

# Split known attacks into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearSVC(
    max_iter=1000,
    dual=False,
    tol=1e-3,
    random_state=42
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm_model.pkl")
joblib.dump(scaler, "models/svm_scaler.pkl")

print("SVM model saved successfully!")