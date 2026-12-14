"""PyTorch model definitions for hazardous near-Earth-object classification."""
import torch
import torch.nn as nn

from src import config


class NEOMLP(nn.Module):
    """Multi-layer perceptron for hazardous-NEO classification."""

    def __init__(self, n_features, hidden_dims=config.HIDDEN_DIMS, dropout=config.DROPOUT):
        """Stack Linear -> BatchNorm -> ReLU -> Dropout blocks plus one output unit.

        Args:
            n_features: Number of input features.
            hidden_dims: Widths of the hidden layers, applied in order.
            dropout: Dropout probability applied after each hidden block.
        """
        super().__init__()
        layers = []
        in_dim = n_features
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Return one hazardous-class logit per row of ``x``, shape ``(batch,)``.

        The final Linear layer has a single unit, hence ``squeeze(-1)``; no
        sigmoid is applied because training uses ``BCEWithLogitsLoss``.
        """
        return self.net(x).squeeze(-1)
