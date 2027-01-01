
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("processed/cleaned_dataset.csv")

unknown = ["MITM", "Fingerprinting"]
known_df = df[~df["Attack_type"].isin(unknown)].copy()

sample_df = (
    known_df.groupby("Attack_type", group_keys=False)
    .sample(n=4000, random_state=42)
    .reset_index(drop=True)
)

X = sample_df.drop(columns=["Attack_label", "Attack_type"])
y = sample_df["Attack_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

parameters = {
    "C": [1, 5, 10, 20, 50],
    "gamma": ["scale", 0.001, 0.01, 0.1],
}

search = RandomizedSearchCV(
    SVC(kernel="rbf", cache_size=1000),
    parameters,
    n_iter=8,
    cv=3,
    scoring="f1_macro",
    n_jobs=2,
    random_state=42,
    verbose=2
)

print("Starting hyperparameter tuning...")
search.fit(X_train, y_train)

best_model = search.best_estimator_
predictions = best_model.predict(X_test)

print("\nBest parameters:", search.best_params_)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/svm_tuned_model.pkl")
joblib.dump(scaler, "models/svm_tuned_scaler.pkl")

print("Tuned model saved successfully!")
