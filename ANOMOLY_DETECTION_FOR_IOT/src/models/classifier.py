"""MLP classifier for binary benign/anomaly detection on IoT flow features.

The network is a stack of ``Linear -> BatchNorm -> ReLU -> Dropout`` blocks
followed by a residual block and a single sigmoid output, so ``forward``
returns one anomaly probability per sample.
"""
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """Pre-activation residual block that keeps the feature width unchanged.

    Shapes are preserved, so this block can be inserted at any point of the
    MLP where ``x`` has ``dim`` channels.
    """

    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            # No final ReLU here: the activation is applied after the skip add.
            nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        """Add the block output to the identity path, then apply ReLU."""
        return self.act(x + self.block(x))

class AnomalyClassifier(nn.Module):
    """Binary anomaly classifier over standardised network-flow features.

    Args:
        input_dim: Number of input features.
        hidden_dims: Widths of the successive dense blocks.
        dropout: Dropout probability used in every block.
    """

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float = 0.3):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers += [
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev_dim = h_dim

        # One residual block at the narrowest width (prev_dim == last hidden dim).
        layers.append(ResidualBlock(prev_dim, dropout))

        layers += [
            nn.Linear(prev_dim, 1),
            # Sigmoid yields a probability in [0, 1]; training applies BCEWithLogits
            # to the same scalar, so this output is reused for inference only.
            nn.Sigmoid(),
        ]
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return anomaly probabilities of shape ``(batch,)`` for input ``(batch, input_dim)``."""
        return self.network(x).squeeze(1)

def build_classifier(config, n_features: int, device: torch.device) -> AnomalyClassifier:
    """Create an ``AnomalyClassifier`` using the hidden sizes/dropout from ``config``.

    Args:
        config: Configuration module exposing ``CLF_HIDDEN`` and ``CLF_DROPOUT``.
        n_features: Number of input features.
        device: Device the model is moved to.

    Returns:
        The classifier ready for training on ``device``.
    """
    model = AnomalyClassifier(
        input_dim=n_features,
        hidden_dims=config.CLF_HIDDEN,
        dropout=config.CLF_DROPOUT,
    ).to(device)
    return model
