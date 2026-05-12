"""
Training loop and utilities for the surrogate model.

Key ideas:
  - We split the 150K dataset into train/val/test
  - Train to minimize MSE on all metrics simultaneously (multi-task regression)
  - Use cosine annealing LR schedule for smooth convergence
  - Log metrics and optionally save checkpoints
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split


@dataclass
class TrainConfig:
    """Hyperparameters for training."""
    epochs: int = 100
    batch_size: int = 512
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    val_fraction: float = 0.1
    test_fraction: float = 0.05
    checkpoint_dir: Optional[str] = None
    device: str = "auto"    # "auto" | "cpu" | "cuda" | "mps"
    log_every: int = 10     # log every N epochs

    def get_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)


@dataclass
class TrainHistory:
    """Records training progress."""
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    epochs: list[int] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_epoch: int = 0


def prepare_data(
    X: np.ndarray,
    y: np.ndarray,
    config: TrainConfig,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader, nn.Module, nn.Module]:
    """
    Normalize data and split into train/val/test DataLoaders.

    We normalize both X (boundary coefficients) and y (metrics) to zero mean,
    unit variance. This is crucial because:
      - r_cos/z_sin coefficients can span many orders of magnitude
      - Different metrics (aspect_ratio, QI) have completely different scales

    Returns:
        train_loader, val_loader, test_loader, x_normalizer, y_normalizer
    """
    from fusion_exp.surrogate import FeatureNormalizer

    # Remove samples with any NaN target
    valid_mask = ~np.isnan(y).any(axis=1)
    X, y = X[valid_mask], y[valid_mask]
    print(f"  Using {valid_mask.sum():,} / {len(valid_mask):,} samples (filtered NaN targets)")

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    # Fit normalizers on full dataset (train only)
    x_norm = FeatureNormalizer(X_t.shape[1])
    x_norm.fit(X_t)
    y_norm = FeatureNormalizer(y_t.shape[1])
    y_norm.fit(y_t)

    X_norm = x_norm.normalize(X_t)
    y_norm_data = y_norm.normalize(y_t)

    dataset = TensorDataset(X_norm, y_norm_data)

    n = len(dataset)
    n_test = int(n * config.test_fraction)
    n_val = int(n * config.val_fraction)
    n_train = n - n_val - n_test

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size * 4, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size * 4, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, x_norm.to(device), y_norm.to(device)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch, return mean loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch)
        # Handle ensemble (returns mean, std)
        if isinstance(pred, tuple):
            pred = pred[0]
        loss = nn.functional.mse_loss(pred, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Run evaluation, return mean loss."""
    model.eval()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        pred = model(X_batch)
        if isinstance(pred, tuple):
            pred = pred[0]
        loss = nn.functional.mse_loss(pred, y_batch)
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


def train(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    config: Optional[TrainConfig] = None,
    progress_callback=None,
) -> tuple[nn.Module, TrainHistory, "FeatureNormalizer", "FeatureNormalizer"]:
    """
    Full training loop with validation, LR scheduling, and checkpointing.

    Args:
        model: The surrogate model (ResidualMLP or EnsembleSurrogate)
        X: Feature matrix, shape (n_samples, n_features)
        y: Target matrix, shape (n_samples, n_metrics)
        config: Training hyperparameters
        progress_callback: Optional callable(epoch, train_loss, val_loss) for UI updates

    Returns:
        (trained_model, history, x_normalizer, y_normalizer)
    """
    if config is None:
        config = TrainConfig()

    device = config.get_device()
    print(f"Training on: {device}")
    model = model.to(device)

    train_loader, val_loader, test_loader, x_norm, y_norm = prepare_data(X, y, config, device)
    print(f"  Train: {len(train_loader.dataset):,} | Val: {len(val_loader.dataset):,} | Test: {len(test_loader.dataset):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.learning_rate * 0.01
    )

    history = TrainHistory()
    best_state = None
    start = time.time()

    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = eval_epoch(model, val_loader, device)
        scheduler.step()

        history.train_losses.append(train_loss)
        history.val_losses.append(val_loss)
        history.epochs.append(epoch)

        if val_loss < history.best_val_loss:
            history.best_val_loss = val_loss
            history.best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % config.log_every == 0:
            elapsed = time.time() - start
            lr = scheduler.get_last_lr()[0]
            print(
                f"  Epoch {epoch:4d}/{config.epochs} | "
                f"train={train_loss:.4f} | val={val_loss:.4f} | "
                f"lr={lr:.2e} | {elapsed:.0f}s"
            )

        if progress_callback is not None:
            progress_callback(epoch, train_loss, val_loss)

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final test evaluation
    test_loss = eval_epoch(model, test_loader, device)
    print(f"\nBest epoch: {history.best_epoch} (val={history.best_val_loss:.4f})")
    print(f"Test MSE (normalized): {test_loss:.4f}")

    # Save checkpoint
    if config.checkpoint_dir:
        ckpt_path = Path(config.checkpoint_dir) / "best_surrogate.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "x_norm_mean": x_norm.mean.cpu(),
            "x_norm_std": x_norm.std.cpu(),
            "y_norm_mean": y_norm.mean.cpu(),
            "y_norm_std": y_norm.std.cpu(),
            "history": history,
            "config": config,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    return model, history, x_norm, y_norm


def load_checkpoint(path: str, model: nn.Module) -> tuple[nn.Module, dict]:
    """Load a saved model checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt
