"""
Dataset loading and preprocessing for the ConStellaration challenge.

The dataset contains ~182,000 stellarator plasma boundaries, each described by:
  - Fourier coefficients (r_cos, z_sin) that define the 3D surface shape
  - Physics metrics computed by VMEC++ equilibrium solver

Configs available:
  - "default": vacuum (no plasma pressure), ~182K samples
  - "finite_beta_1pct" to "finite_beta_5pct": with plasma pressure
  - "vmecpp_wout": raw VMEC++ output format

PERFORMANCE NOTE:
  Never use ds[i] in a loop — HuggingFace Arrow datasets are column-oriented.
  Row access triggers full nested-struct deserialization on every call.
  Use load_into_memory() which does ONE batch read (ds[:n]) and returns
  plain numpy arrays. 50-100x faster for any bulk access pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ConstellarationData:
    """
    In-memory representation of a ConStellaration dataset slice.

    All data is loaded eagerly from Arrow in a single batch read.
    Access is O(1) — just numpy indexing, no deserialization.

    Attributes:
        r_cos:          shape (n, n_modes_r) — R Fourier cosine coefficients
        z_sin:          shape (n, n_modes_z) — Z Fourier sine coefficients
        n_field_periods: shape (n,) — toroidal symmetry count per sample
        metrics:        dict of metric_name → np.ndarray shape (n,)
        n:              total number of samples
    """
    r_cos: np.ndarray             # (n, n_modes)
    z_sin: np.ndarray             # (n, n_modes)
    n_field_periods: np.ndarray   # (n,) int
    metrics: dict[str, np.ndarray]
    n: int

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        """Single-sample access for compatibility (but prefer batch ops)."""
        return {
            "r_cos": self.r_cos[idx],
            "z_sin": self.z_sin[idx],
            "n_field_periods": int(self.n_field_periods[idx]),
            "metrics": {k: float(v[idx]) for k, v in self.metrics.items()},
        }

    def metric(self, name: str) -> np.ndarray:
        """Get a metric array by name. Returns NaN array if missing."""
        return self.metrics.get(name, np.full(self.n, np.nan))

    def to_dataframe(self) -> pd.DataFrame:
        """Flat DataFrame of all scalar data (no Fourier arrays)."""
        df = pd.DataFrame({
            "n_field_periods": self.n_field_periods,
            **self.metrics,
        })
        df.index.name = "idx"
        return df

    def build_xy(
        self,
        target_keys: list[str] = (
            "aspect_ratio",
            "qi",
            "max_elongation",
            "average_triangularity",
            "vacuum_well",
            "minimum_normalized_magnetic_gradient_scale_length",
        ),
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Build (X, y) arrays ready for ML training — all-numpy, no loops.

        Returns:
            X: (n, 2*n_modes) — flattened [r_cos | z_sin] feature vectors
            y: (n, n_targets) — target metric values
            names: list of target metric names
        """
        X = np.concatenate([self.r_cos, self.z_sin], axis=1).astype(np.float32)

        target_keys = [k for k in target_keys]
        y_cols = [self.metric(k) for k in target_keys]
        y = np.stack(y_cols, axis=1).astype(np.float32)

        return X, y, target_keys


def load_into_memory(
    config: str = "default",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> ConstellarationData:
    """
    Download (or use cache) and eagerly load dataset samples into RAM.

    Uses a SINGLE batch read (ds[:n]) instead of n row reads — this is
    the correct way to access HuggingFace Arrow datasets in bulk.

    First call: downloads ~1 GB from HuggingFace (cached in ~/.cache/huggingface)
    Subsequent calls: reads from local Arrow cache (~seconds)

    Args:
        config: "default" | "finite_beta_1pct" | ... | "finite_beta_5pct"
        max_samples: Cap on samples to load (None = all)
        cache_dir: Override HuggingFace cache location

    Returns:
        ConstellarationData with numpy arrays in memory
    """
    import os
    import warnings
    from datasets import load_dataset as hf_load

    # Public dataset — no token needed, suppress the warning
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    warnings.filterwarnings("ignore", message=".*unauthenticated.*")

    print(f"Loading dataset '{config}' from HuggingFace (uses cache after first run)…")
    hf_ds = hf_load(
        "proxima-fusion/constellaration",
        name=config,
        cache_dir=cache_dir,
    )
    train = hf_ds["train"]

    n = min(max_samples, len(train)) if max_samples else len(train)
    print(f"  Dataset size: {len(train):,}  |  Loading: {n:,} samples")

    # ONE batch read — fast Arrow columnar extraction
    # The dataset is FLAT: columns named "boundary.r_cos", "metrics.aspect_ratio", etc.
    print("  Batch-reading from Arrow cache…", end=" ", flush=True)
    batch = train[:n]
    print("done.")

    # Fourier coefficients: each sample has a 2D array (mpol+1, 2*ntor+1)
    # Sequences may have variable inner length — pad to max if needed
    r_cos_raw = batch["boundary.r_cos"]   # list of n 2D lists
    z_sin_raw = batch["boundary.z_sin"]

    # Flatten each sample's 2D mode array → 1D, then zero-pad to max length
    def flatten_and_pad(seqs):
        flat = [np.array(s, dtype=np.float32).flatten() for s in seqs]
        max_len = max(len(f) for f in flat)
        padded = np.zeros((len(flat), max_len), dtype=np.float32)
        for i, f in enumerate(flat):
            padded[i, :len(f)] = f
        return padded

    r_cos = flatten_and_pad(r_cos_raw)
    z_sin = flatten_and_pad(z_sin_raw)
    nfp   = np.array(batch["boundary.n_field_periods"], dtype=np.int32)

    # Scalar metrics — columns prefixed with "metrics."
    metric_col_prefix = "metrics."
    metrics: dict[str, np.ndarray] = {}
    for col in train.features:
        if col.startswith(metric_col_prefix) and col not in ("metrics.id", "metrics.json"):
            short_name = col[len(metric_col_prefix):]
            vals = batch[col]
            # Replace None with NaN
            arr = np.array(
                [float(v) if v is not None else np.nan for v in vals],
                dtype=np.float32,
            )
            metrics[short_name] = arr

    print(f"  Loaded: r_cos {r_cos.shape}, metrics: {sorted(metrics.keys())}")
    return ConstellarationData(
        r_cos=r_cos, z_sin=z_sin, n_field_periods=nfp,
        metrics=metrics, n=n,
    )


# ── backwards-compatible aliases ─────────────────────────────────────────────

def load_dataset(
    config: str = "default",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
    streaming: bool = False,
) -> ConstellarationData:
    """Alias for load_into_memory (preferred)."""
    if streaming:
        raise ValueError(
            "streaming=True is not supported with load_into_memory. "
            "Use `datasets.load_dataset(..., streaming=True)` directly."
        )
    return load_into_memory(config=config, max_samples=max_samples, cache_dir=cache_dir)


def extract_boundary_coeffs(data: "ConstellarationData", idx: int = 0):
    """Extract (r_cos, z_sin, nfp) for sample idx from a ConstellarationData object."""
    return (
        data.r_cos[idx].astype(np.float64),
        data.z_sin[idx].astype(np.float64),
        int(data.n_field_periods[idx]),
    )


def to_dataframe(dataset, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Convert dataset to pandas DataFrame of scalar metrics."""
    if isinstance(dataset, ConstellarationData):
        df = dataset.to_dataframe()
        return df.iloc[:max_samples] if max_samples else df
    # Fallback for raw HF Dataset (slow — use load_into_memory instead)
    raise TypeError(
        "Pass a ConstellarationData object (from load_into_memory). "
        "Iterating raw HuggingFace datasets row-by-row is ~100x slower."
    )


def build_surrogate_dataset(
    dataset: ConstellarationData,
    max_samples: Optional[int] = None,
    target_keys: list[str] = (
        "aspect_ratio",
        "qi",
        "max_elongation",
        "average_triangularity",
        "vacuum_well",
        "minimum_normalized_magnetic_gradient_scale_length",
    ),
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (X, y) ML arrays from a ConstellarationData object."""
    if not isinstance(dataset, ConstellarationData):
        raise TypeError("Pass a ConstellarationData (from load_into_memory).")
    if max_samples and max_samples < dataset.n:
        # Slice the data object
        dataset = ConstellarationData(
            r_cos=dataset.r_cos[:max_samples],
            z_sin=dataset.z_sin[:max_samples],
            n_field_periods=dataset.n_field_periods[:max_samples],
            metrics={k: v[:max_samples] for k, v in dataset.metrics.items()},
            n=max_samples,
        )
    return dataset.build_xy(target_keys=list(target_keys))
