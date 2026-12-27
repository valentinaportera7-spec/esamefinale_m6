
import torch
import pandas as pd

from backend.models.vae import VAE, vae_loss

# 1. Caricamento dati preprocessati
df = pd.read_csv("data/processed/pima_processed.csv")

# Escludiamo Outcome
X = df.drop(columns=["Outcome"])

# Conversione in tensore PyTorch
X_tensor = torch.tensor(
    X.values,
    dtype=torch.float32
)

# 2. Inizializzazione VAE
model = VAE(
    input_dim=8,
    hidden_dim=32,
    latent_dim=3
)

# 3. Forward pass
reconstruction, mu, logvar = model(X_tensor)

# 4. Calcolo loss
loss = vae_loss(
    reconstruction,
    X_tensor,
    mu,
    logvar
)

# 5. Generazione di 10 campioni sintetici
synthetic_data = model.generate(10)

# RISULTATI
print("INPUT:", X_tensor.shape)
print("RICOSTRUZIONE:", reconstruction.shape)
print("MEDIA LATENTE:", mu.shape)
print("LOG-VARIANZA:", logvar.shape)
print("LOSS:", loss.item())
print("DATI SINTETICI:", synthetic_data.shape)

print("\nPRIMI 5 CAMPIONI SINTETICI:")
print(synthetic_data[:5])
