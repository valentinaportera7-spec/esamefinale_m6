
import torch
import torch.nn as nn


class VAE(nn.Module):

    def __init__(self, input_dim=8, hidden_dim=32, latent_dim=3):
        super(VAE, self).__init__()

        # ENCODER
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )

        # Media e log-varianza dello spazio latente
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # DECODER
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    # REPARAMETERIZATION TRICK
    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    # FORWARD
    def forward(self, x):

        h = self.encoder(x)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar

    # GENERAZIONE DI DATI SINTETICI
    def generate(self, num_samples):

        z = torch.randn(num_samples, 3)

        with torch.no_grad():
            synthetic_data = self.decoder(z)

        return synthetic_data


# FUNZIONE DI LOSS
def vae_loss(reconstruction, original, mu, logvar):

    reconstruction_loss = nn.functional.mse_loss(
        reconstruction,
        original,
        reduction="sum"
    )

    kl_divergence = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_divergence
