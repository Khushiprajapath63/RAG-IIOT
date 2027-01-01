"""Train the SVM for known attacks on log-scaled features.

The raw columns run from 0 to 4e9, so a few large values squeeze everything
else together after StandardScaler. The RBF kernel needs them on a log scale.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

UNKNOWN = ["MITM", "Fingerprinting"]
# Checksums, counters and timestamps do not describe the attack type
NOISE = ["tcp.checksum", "icmp.checksum", "tcp.ack_raw",
         "icmp.transmit_timestamp", "udp.stream"]


def svm_split(df):
    """Return the SVM's (train, test) rows. evaluate_hybrid.py uses this too."""
    sample = (df[~df["Attack_type"].isin(UNKNOWN)]
              .groupby("Attack_type").sample(n=4000, random_state=42))
    return train_test_split(
        sample, test_size=0.2, random_state=42, stratify=sample["Attack_type"])


if __name__ == "__main__":
    df = pd.read_csv("processed/cleaned_dataset.csv", low_memory=False)
    features = [
        c for c in df.columns if c not in ("Attack_label", "Attack_type", *NOISE)
    ]
    train, test = svm_split(df)

    model = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("svm", SVC(kernel="rbf", cache_size=1000)),
    ])

    # Searching on part of the training rows picks the same kind of settings
    # much faster; the winner is then trained on all of them.
    part = train.groupby("Attack_type").sample(n=1000, random_state=0)
    search = GridSearchCV(
        model, {"svm__C": [20, 100], "svm__gamma": [0.1, 0.5, 1]},
        cv=3, scoring="f1_macro", n_jobs=4)
    search.fit(part[features], part["Attack_type"])
    print("Best parameters:", search.best_params_,
          f"cross-validated macro F1 {search.best_score_:.4f}")

    model.set_params(**search.best_params_).fit(train[features], train["Attack_type"])

    predictions = model.predict(test[features])
    print(f"\nAccuracy: {accuracy_score(test['Attack_type'], predictions):.4f}")
    print(f"Macro F1: {f1_score(test['Attack_type'], predictions, average='macro'):.4f}")
    print(classification_report(test["Attack_type"], predictions))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/svm_log_pipeline.pkl")
    print("Saved models/svm_log_pipeline.pkl")
