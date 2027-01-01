
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import pickle

# -----------------------------
# Load SVM
# -----------------------------
svm = joblib.load("models/svm_tuned_model.pkl")
svm_scaler = joblib.load("models/svm_tuned_scaler.pkl")

# -----------------------------
# Load VAE
# -----------------------------
with open("models/vae_features.pkl", "rb") as f:
    vae_features = pickle.load(f)

with open("models/vae_scaler.pkl", "rb") as f:
    vae_scaler = pickle.load(f)

threshold = float(np.load("models/evt_threshold.npy"))


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU()
        )

        self.mean = nn.Linear(64, latent_dim)
        self.log_var = nn.Linear(64, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.mean(encoded)
        log_var = self.log_var(encoded)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)

        return self.decoder(z), mu, log_var


checkpoint = torch.load(
    "models/vae_model.pth",
    map_location="cpu"
)

vae = VAE(
    checkpoint["input_dim"],
    checkpoint["latent_dim"]
)

vae.load_state_dict(checkpoint["state_dict"])
vae.eval()


# -----------------------------
# Hybrid prediction function
# -----------------------------
def predict_traffic(data):

    # Check required features
    missing = [f for f in vae_features if f not in data.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    # SVM prediction
    svm_input = data[vae_features].to_numpy(dtype=np.float32)

    svm_scaled = svm_scaler.transform(
    pd.DataFrame(svm_input, columns=vae_features)
    )
    svm_prediction = svm.predict(svm_scaled)

    decision_scores = svm.decision_function(svm_scaled)

    # Decision score (not a calibrated probability)
    if decision_scores.ndim == 1:
        confidence = np.abs(decision_scores)
    else:
        confidence = np.max(decision_scores, axis=1)

    # VAE anomaly detection
    vae_input = vae_scaler.transform(
    data[vae_features].to_numpy(dtype=np.float32)
    )

    tensor = torch.tensor(vae_input, dtype=torch.float32)

    with torch.no_grad():
        encoded = vae.encoder(tensor)
        mu = vae.mean(encoded)
        reconstructed = vae.decoder(mu)

        errors = torch.mean(
            (tensor - reconstructed) ** 2,
            dim=1
        ).numpy()

    anomaly = errors > threshold

    # Combine results
    results = []

    for i in range(len(data)):

        if anomaly[i]:
            if svm_prediction[i] == "Normal":
                status = "Potential Unknown Attack"
            else:
                status = "Known Attack + Anomalous"
        else:
            status = svm_prediction[i]

        results.append({
            "svm_prediction": svm_prediction[i],
            "svm_decision_score": round(float(confidence[i]), 4),
            "reconstruction_error": round(float(errors[i]), 6),
            "is_anomaly": bool(anomaly[i]),
            "final_status": status
        })

    return pd.DataFrame(results)


# -----------------------------
# Test on sample traffic
# -----------------------------
if __name__ == "__main__":

    df = pd.read_csv("processed/cleaned_dataset.csv")

    sample = df.sample(10, random_state=42)

    predictions = predict_traffic(sample)

    print("\n===== HYBRID DETECTOR RESULTS =====")
    print(predictions.to_string(index=False))

    predictions.to_csv(
        "processed/hybrid_test_results.csv",
        index=False
    )

    print("\nSaved: processed/hybrid_test_results.csv")
