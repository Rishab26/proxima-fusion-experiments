"""
Modal cloud training job for the ConStellaration surrogate model.

This runs training on Modal's GPU infrastructure — much faster than a laptop.

Usage:
  # Run training on Modal (T4 GPU, ~5-15 min for 100K samples):
  uv run modal run modal_jobs/train.py

  # Deploy as a persistent function:
  uv run modal deploy modal_jobs/train.py

  # Run with custom args:
  uv run modal run modal_jobs/train.py::train_surrogate \
    --n-samples 100000 --epochs 200 --hidden-dim 1024

Environment variables:
  HF_TOKEN: HuggingFace token (optional, for private dataset access)
"""

import modal

# ──────────────────────────────────────────────────────────────────────────────
# Modal App Definition
# ──────────────────────────────────────────────────────────────────────────────
app = modal.App("constellaration-surrogate")

# Persistent volume for saving checkpoints across runs
volume = modal.Volume.from_name("constellaration-checkpoints", create_if_missing=True)
CHECKPOINT_DIR = "/checkpoints"

# Container image: Ubuntu + NetCDF (for VMEC++) + all Python deps
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libnetcdf-dev", "libnetcdf-c++4-dev", "git")
    .pip_install(
        "constellaration",
        "torch>=2.0",
        "datasets>=2.0",
        "huggingface-hub>=0.20",
        "scikit-learn>=1.3",
        "pandas>=2.0",
        "numpy>=1.24",
        "tqdm>=4.65",
        "rich>=13.0",
    )
    .add_local_python_source("fusion_exp")  # Include our src package
)


# ──────────────────────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────────────────────
@app.function(
    image=image,
    gpu="T4",           # Options: "T4", "A10G", "A100" (check Modal pricing)
    timeout=60 * 60,    # 1 hour max
    volumes={CHECKPOINT_DIR: volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required=False)],
)
def train_surrogate(
    config: str = "default",
    n_samples: int = 50_000,
    epochs: int = 150,
    batch_size: int = 512,
    hidden_dim: int = 512,
    n_blocks: int = 6,
    dropout: float = 0.1,
    lr: float = 3e-4,
    targets: list[str] = (
        "aspect_ratio",
        "qi",
        "max_elongation",
        "average_triangularity",
        "vacuum_well",
        "minimum_normalized_magnetic_gradient_scale_length",
    ),
) -> dict:
    """
    Train the surrogate model on Modal GPU.

    Args:
        config: Dataset configuration ("default", "finite_beta_1pct", etc.)
        n_samples: Number of training samples to use
        epochs: Training epochs
        batch_size: Batch size
        hidden_dim: Hidden layer width
        n_blocks: Number of residual blocks
        dropout: Dropout rate
        lr: Learning rate
        targets: Which metrics to predict

    Returns:
        Dictionary with training results and checkpoint path
    """
    import os
    import sys
    import time
    from pathlib import Path

    print(f"=== ConStellaration Surrogate Training ===")
    print(f"  Config: {config}")
    print(f"  Samples: {n_samples:,}")
    print(f"  Epochs: {epochs}")
    print(f"  Model: hidden_dim={hidden_dim}, n_blocks={n_blocks}")

    # Import our modules
    from fusion_exp.data import load_dataset, build_surrogate_dataset
    from fusion_exp.surrogate import build_surrogate, SurrogateConfig
    from fusion_exp.training import train, TrainConfig

    # 1. Load dataset
    t0 = time.time()
    print("\n[1/3] Loading dataset from HuggingFace...")
    ds = load_dataset(config=config, max_samples=n_samples)
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # 2. Build feature matrix
    print("\n[2/3] Building feature matrix...")
    t1 = time.time()
    X, y, target_names = build_surrogate_dataset(
        ds, max_samples=n_samples, target_keys=list(targets)
    )
    print(f"  X: {X.shape}, y: {y.shape} — built in {time.time() - t1:.1f}s")

    # 3. Build and train model
    print("\n[3/3] Training model...")
    cfg = SurrogateConfig(
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
    )
    model = build_surrogate(input_dim=X.shape[1], output_dim=y.shape[1], config=cfg)

    checkpoint_path = str(Path(CHECKPOINT_DIR) / f"surrogate_{config}_{n_samples}.pt")
    tcfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        checkpoint_dir=CHECKPOINT_DIR,
        log_every=10,
    )
    trained_model, history, x_norm, y_norm = train(model, X, y, config=tcfg)

    # Commit the volume so checkpoint persists
    volume.commit()

    results = {
        "config": config,
        "n_samples": n_samples,
        "target_names": target_names,
        "best_val_loss": history.best_val_loss,
        "best_epoch": history.best_epoch,
        "final_train_loss": history.train_losses[-1],
        "checkpoint_path": checkpoint_path,
        "input_dim": X.shape[1],
        "output_dim": y.shape[1],
    }
    print(f"\n=== Training complete ===")
    print(f"  Best val loss: {results['best_val_loss']:.4f} (epoch {results['best_epoch']})")
    print(f"  Checkpoint: {checkpoint_path}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Batch evaluation function (run VMEC++ on many boundaries in parallel)
# ──────────────────────────────────────────────────────────────────────────────
@app.function(
    image=image,
    timeout=60 * 30,
    volumes={CHECKPOINT_DIR: volume},
)
def evaluate_boundaries(
    boundaries: list[dict],
    problem_name: str = "geometric",
) -> list[dict]:
    """
    Evaluate multiple plasma boundaries using the full VMEC++ forward model.
    Run this to verify surrogate-optimized designs before leaderboard submission.

    Args:
        boundaries: List of dicts with keys "r_cos", "z_sin", "n_field_periods"
        problem_name: "geometric" | "simple_qi" | "mhd_stable_qi"

    Returns:
        List of evaluation results with physics metrics
    """
    import numpy as np

    results = []
    for i, b in enumerate(boundaries):
        print(f"Evaluating boundary {i+1}/{len(boundaries)}...")
        try:
            from constellaration import forward_model, problems, initial_guess

            # Reconstruct boundary from coefficients
            # (Exact API depends on installed constellaration version)
            # This is a placeholder — adapt based on actual package API
            result = {
                "idx": i,
                "r_cos_shape": np.array(b["r_cos"]).shape,
                "z_sin_shape": np.array(b["z_sin"]).shape,
                "n_field_periods": b.get("n_field_periods", 1),
                "status": "pending_vmec_api",
            }
            results.append(result)

        except Exception as e:
            results.append({"idx": i, "error": str(e)})

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Local entrypoint (called when you run `modal run modal_jobs/train.py`)
# ──────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def main():
    """Default run: train surrogate on 50K samples."""
    print("Launching surrogate training on Modal...")
    result = train_surrogate.remote(
        config="default",
        n_samples=50_000,
        epochs=150,
    )
    print("\nResults:")
    for k, v in result.items():
        print(f"  {k}: {v}")
