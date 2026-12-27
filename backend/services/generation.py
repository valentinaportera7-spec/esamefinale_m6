
import os
import torch
import pandas as pd
import joblib

from backend.models.vae import VAE


def generate_synthetic_data(num_samples=768):

    # Carica modello addestrato
    model = VAE(input_dim=8, hidden_dim=32, latent_dim=3)

    model.load_state_dict(
        torch.load(
            "backend/saved_models/vae_model.pth",
            map_location="cpu"
        )
    )

    model.eval()

    # Genera nuovi dati nello spazio latente
    with torch.no_grad():
        synthetic_scaled = model.generate(num_samples)

    synthetic_scaled = synthetic_scaled.numpy()

    # Carica scaler originale
    scaler = joblib.load("data/processed/scaler.pkl")

    # Riporta i dati alla scala originale
    synthetic_original = scaler.inverse_transform(synthetic_scaled)

    # Ricostruisce il DataFrame
    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    synthetic_df = pd.DataFrame(
        synthetic_original,
        columns=columns
    )

    # Salva dataset sintetico
    os.makedirs("data/synthetic", exist_ok=True)

    output_path = "data/synthetic/pima_synthetic.csv"
    synthetic_df.to_csv(output_path, index=False)

    print("Generazione completata!")
    print("Dataset salvato in:", output_path)
    print("\nPrime 5 righe:")
    print(synthetic_df.head())

    return synthetic_df


if __name__ == "__main__":
    generate_synthetic_data()
