"""
Neural surrogate models for stellarator metric prediction.

A surrogate model is a fast neural network that learns to predict the
output of an expensive physics simulation (VMEC++) from the input parameters
(boundary Fourier coefficients).

Once trained, the surrogate can:
1. Replace VMEC++ in the optimization loop (100-10000x faster)
2. Enable gradient-based optimization via backpropagation
3. Provide uncertainty estimates (with Bayesian or ensemble methods)

Architecture choices:
  - ResidualMLP: Simple but effective for tabular data
  - TransformerSurrogate: Treats Fourier coefficients as a sequence
  - EnsembleSurrogate: Multiple models for uncertainty quantification
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """A residual block: output = LayerNorm(x + MLP(x))."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class ResidualMLP(nn.Module):
    """
    Residual MLP surrogate — the workhorse model.

    Maps flattened Fourier boundary coefficients → physics metrics.

    Architecture:
        Input projection → N residual blocks → output projection

    This is the recommended starting point for surrogate modeling because:
    - Fast to train (~minutes on CPU, seconds on GPU)
    - Handles tabular input well
    - Residual connections prevent vanishing gradients
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        n_blocks: int = 6,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Size of input feature vector (= 2 * n_fourier_modes)
            output_dim: Number of metrics to predict
            hidden_dim: Width of hidden layers
            n_blocks: Number of residual blocks (depth)
            dropout: Dropout probability for regularization
        """
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

        # Initialize output projection near zero (conservative predictions)
        nn.init.zeros_(self.output_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape (batch_size, input_dim)
        Returns:
            shape (batch_size, output_dim)
        """
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


class EnsembleSurrogate(nn.Module):
    """
    Ensemble of ResidualMLP models for uncertainty quantification.

    By training N independent models, we can estimate prediction uncertainty:
        mean = average of model predictions
        uncertainty = std of model predictions (epistemic uncertainty)

    High uncertainty → boundary is out-of-distribution → VMEC++ needed.
    Low uncertainty → surrogate is confident → skip VMEC++.
    """

    def __init__(self, n_models: int = 5, **model_kwargs):
        """
        Args:
            n_models: Number of ensemble members (5 is a good default)
            **model_kwargs: Arguments for ResidualMLP
        """
        super().__init__()
        self.models = nn.ModuleList([
            ResidualMLP(**model_kwargs) for _ in range(n_models)
        ])

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mean: shape (batch, output_dim) — ensemble mean prediction
            std: shape (batch, output_dim) — ensemble std (uncertainty)
        """
        preds = torch.stack([m(x) for m in self.models], dim=0)  # (n_models, batch, out)
        return preds.mean(dim=0), preds.std(dim=0)


class FeatureNormalizer(nn.Module):
    """
    Running mean/std normalizer for input features and output targets.

    Critical for training stability — Fourier coefficients and metrics
    have very different scales.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.fitted = False

    def fit(self, X: torch.Tensor):
        """Compute statistics from training data."""
        self.mean = X.mean(dim=0)
        self.std = X.std(dim=0).clamp(min=1e-8)
        self.fitted = True

    def normalize(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mean) / self.std

    def denormalize(self, X: torch.Tensor) -> torch.Tensor:
        return X * self.std + self.mean


@dataclass
class SurrogateConfig:
    """Configuration for the surrogate model."""
    hidden_dim: int = 512
    n_blocks: int = 6
    dropout: float = 0.1
    n_ensemble: int = 1      # 1 = single model, >1 = ensemble
    use_uncertainty: bool = False


def build_surrogate(
    input_dim: int,
    output_dim: int,
    config: Optional[SurrogateConfig] = None,
) -> nn.Module:
    """
    Factory function to build a surrogate model.

    Args:
        input_dim: Size of boundary feature vector
        output_dim: Number of metrics to predict
        config: Model configuration

    Returns:
        PyTorch module ready for training
    """
    if config is None:
        config = SurrogateConfig()

    model_kwargs = dict(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=config.hidden_dim,
        n_blocks=config.n_blocks,
        dropout=config.dropout,
    )

    if config.n_ensemble > 1:
        return EnsembleSurrogate(n_models=config.n_ensemble, **model_kwargs)
    return ResidualMLP(**model_kwargs)
