import joblib
import pandas as pd

from vae_detector import VAEDetector

svm = joblib.load("models/svm_tuned_model.pkl")
svm_scaler = joblib.load("models/svm_tuned_scaler.pkl")
normal_vae = VAEDetector.load("models/vae_v4_normal.pth")
known_vae = VAEDetector.load("models/vae_v4_known.pth")


def final_status(svm_prediction, is_anomaly, is_unfamiliar):
    """Combine the three model outputs for one row.

    The SVM can only answer with a class it was trained on, so it gives unknown
    attacks the name of a known one. The known-traffic VAE overrides it. The
    normal-traffic VAE decides whether there is an alarm at all.
    """
    if not is_anomaly:
        return "Normal"
    if is_unfamiliar or svm_prediction == "Normal":
        return "Potential Unknown Attack"
    return svm_prediction


def predict_traffic(data):
    svm_input = svm_scaler.transform(data[list(svm_scaler.feature_names_in_)])
    svm_prediction = svm.predict(svm_input)
    scores = svm.decision_function(svm_input)

    errors = normal_vae.errors(data)
    anomaly = errors > normal_vae.threshold
    unfamiliar = known_vae.is_anomaly(data)

    return pd.DataFrame({
        "svm_prediction": svm_prediction,
        # Decision score (not a calibrated probability)
        "svm_decision_score": scores.max(axis=1).round(4),
        "reconstruction_error": errors.round(6),
        "is_anomaly": anomaly,
        "is_unfamiliar": unfamiliar,
        "final_status": [
            final_status(*row) for row in zip(svm_prediction, anomaly, unfamiliar)
        ],
    })


if __name__ == "__main__":
    df = pd.read_csv("processed/cleaned_dataset.csv", low_memory=False)
    predictions = predict_traffic(df.sample(10, random_state=42))

    print("\n===== HYBRID DETECTOR RESULTS =====")
    print(predictions.to_string(index=False))
    predictions.to_csv("processed/hybrid_test_results.csv", index=False)
    print("\nSaved: processed/hybrid_test_results.csv")
