"""GAN used to synthesise extra anomaly samples for classifier augmentation.

Contains a fully connected ``Generator`` that maps latent noise to the scaled
flow-feature space and a spectrally-normalised ``Discriminator`` that scores
samples as real/fake. ``build_gan`` wires both models onto a device.
"""
import torch
import torch.nn as nn

def weights_init(m):
    """Xavier-normal weight / zero bias initialisation, applied via ``Module.apply``."""
    if isinstance(m, (nn.Linear,)):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class Generator(nn.Module):
    """Expand a latent vector ``(batch, latent_dim)`` into a synthetic feature vector.

    The MLP widens 64 -> 128 -> 256 -> 512 and ends with a Tanh, so generated
    features are bounded to [-1, 1] instead of the full real-valued range.
    """

    def __init__(self, latent_dim: int, output_dim: int):
        super().__init__()
        self.model = nn.Sequential(

            # latent noise -> 128 hidden units
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 128 -> 256
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 256 -> 512
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # 512 -> n_features, Tanh keeps outputs inside [-1, 1]
            nn.Linear(512, output_dim),
            nn.Tanh(),
        )
        self.apply(weights_init)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map noise ``z`` of shape ``(batch, latent_dim)`` to ``(batch, output_dim)``."""
        return self.model(z)

class Discriminator(nn.Module):
    """Binary critic that predicts whether a feature vector is real (1) or generated (0).

    Spectral normalisation on the hidden layers bounds the layer Lipschitz
    constant, which stabilises adversarial training against the generator.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.model = nn.Sequential(

            # n_features -> 512
            nn.utils.spectral_norm(nn.Linear(input_dim, 512)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            # 512 -> 256
            nn.utils.spectral_norm(nn.Linear(512, 256)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            # 256 -> 128
            nn.utils.spectral_norm(nn.Linear(256, 128)),
            nn.LeakyReLU(0.2, inplace=True),

            # single real/fake logit squashed to a probability
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self.apply(weights_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return real/fake probabilities of shape ``(batch, 1)`` for input features ``x``."""
        return self.model(x)

def build_gan(config, n_features: int, device: torch.device):
    """Instantiate a ``(Generator, Discriminator)`` pair sized for ``n_features`` on ``device``.

    Args:
        config: Configuration module exposing ``LATENT_DIM``.
        n_features: Number of flow features the generator must reproduce.
        device: Torch device both models are moved to.

    Returns:
        Tuple ``(G, D)`` of modules ready for training.
    """
    G = Generator(config.LATENT_DIM, n_features).to(device)
    D = Discriminator(n_features).to(device)
    return G, D
