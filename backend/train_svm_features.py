
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("processed/cleaned_dataset.csv")
importance = pd.read_csv("processed/feature_importance.csv")

unknown = ["MITM", "Fingerprinting"]
df = df[~df["Attack_type"].isin(unknown)].copy()

df = (
    df.groupby("Attack_type", group_keys=False)
    .sample(n=4000, random_state=42)
    .reset_index(drop=True)
)

features = importance.head(20)["Feature"].tolist()

X = df[features]
y = df["Attack_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(
    kernel="rbf",
    C=20,
    gamma=0.1,
    cache_size=1000
)

print("Training feature-selected SVM...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm_features_model.pkl")
joblib.dump(scaler, "models/svm_features_scaler.pkl")
joblib.dump(features, "models/svm_features.pkl")

print("Feature-selected SVM saved!")
