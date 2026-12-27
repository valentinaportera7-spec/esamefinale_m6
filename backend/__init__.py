
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

from backend.models.vae import VAE, vae_loss


def train_vae(
    epochs=200,
    batch_size=64,
    learning_rate=0.001
):
    # Riproducibilità
    torch.manual_seed(42)

    # Caricamento dati
    df = pd.read_csv("data/processed/pima_processed.csv")
    X = df.drop(columns=["Outcome"])

    X_tensor = torch.tensor(
        X.values,
        dtype=torch.float32
    )

    dataset = TensorDataset(X_tensor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Modello e ottimizzatore
    model = VAE(input_dim=8, hidden_dim=32, latent_dim=3)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Training
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0

        for (batch,) in loader:
            optimizer.zero_grad()

            reconstruction, mu, logvar = model(batch)

            loss = vae_loss(
                reconstruction,
                batch,
                mu,
                logvar
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataset)

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoca [{epoch + 1}/{epochs}] "
                f"- Loss: {average_loss:.4f}"
            )

    # Salvataggio modello
    os.makedirs("backend/saved_models", exist_ok=True)

    torch.save(
        model.state_dict(),
        "backend/saved_models/vae_model.pth"
    )

    print("\nAddestramento completato!")
    print("Modello salvato in backend/saved_models/vae_model.pth")

    return model


if __name__ == "__main__":
    train_vae()
