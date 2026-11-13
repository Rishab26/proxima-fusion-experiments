"""Build and load a compact training cache from the Hugging Face datasets.

The public datasets are large (hundreds of GB) but training needs only three
small pieces, about 3.3 GB of downloads in total:

* ``proxima-fusion/coilstellaration`` ``results/*.parquet``  (row table, 310 MB)
* ``proxima-fusion/coilstellaration`` ``coilsets/*.parquet`` (coil JSON, 2.4 GB)
* ``proxima-fusion/constellaration`` ``data/*.parquet``      (boundaries, 600 MB)

``build_cache`` joins them into one ``.npz`` of fixed-shape float32 arrays
(~250 MB for the train split) that loads in a second.

The benchmark forbids exposing a model to the eval split during training,
tuning or model selection, so by default only the ``train`` split is cached and
a boundary-disjoint holdout is carved out of it (see ``holdout_mask``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

COILSTELLARATION_REPO = "proxima-fusion/coilstellaration"
COILSTELLARATION_REVISION = "f505cc890ff2f5cf24a6d68f4b5156d0a3fecb5c"
CONSTELLARATION_REPO = "proxima-fusion/constellaration"
CONSTELLARATION_REVISION = "3346beff09e2e57f2b568d49e08e899c82900367"

MAX_COILS = 8
FOURIER_ORDER = 7
N_MODES = 2 * FOURIER_ORDER + 1
BOUNDARY_SHAPE = (5, 9)
NFP_VALUES = (2, 3, 4, 5)
NC_VALUES = (4, 5, 6, 7, 8)
STRATA = ("loose", "medium", "tight")

_RESULT_COLUMNS = [
    "constellaration_boundary_id",
    "desc_coilset_id",
    "reqs/n_coils_per_half_period",
    "boundary.n_field_periods",
    "benchmark/stratification",
    "benchmark/fixed_shape_track",
    "benchmark/variable_shape_track",
    "baseline_labels/meets_relative_error_thresholds",
    "desc_metrics/normalized_coil_to_coil_min_distances/min",
    "desc_metrics/normalized_coil_to_plasma_min_distances/min",
    "desc_metrics/normalized_coil_curvatures/min",
    "desc_metrics/normalized_coil_curvatures/max",
    "desc_metrics/normalized_field_error/max",
    "desc_metrics/normalized_field_error/mean",
]


def shape_index(nfp, nc):
    """Index of an ``(n_field_periods, n_coils)`` pair into a 20-entry table."""
    return (nfp - NFP_VALUES[0]) * len(NC_VALUES) + (nc - NC_VALUES[0])


def _pad_modes(coef: np.ndarray) -> np.ndarray:
    """Pad or truncate ``[C, 2K+1]`` (DESC layout, constant in the middle) to order 7."""
    k = (coef.shape[1] - 1) // 2
    if k == FOURIER_ORDER:
        return coef
    if k > FOURIER_ORDER:
        d = k - FOURIER_ORDER
        return coef[:, d:-d]
    d = FOURIER_ORDER - k
    return np.pad(coef, ((0, 0), (d, d)))


def build_cache(out_path: str | Path, split: str = "train") -> Path:
    """Download, join and save the arrays for ``split`` (``train`` or ``eval``)."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    def fetch(repo, revision, name):
        return hf_hub_download(repo, name, repo_type="dataset", revision=revision)

    cs_files = list_repo_files(
        COILSTELLARATION_REPO, repo_type="dataset", revision=COILSTELLARATION_REVISION
    )
    result_files = sorted(f for f in cs_files if f.startswith(f"results/{split}-"))
    df = pd.concat(
        pd.read_parquet(
            fetch(COILSTELLARATION_REPO, COILSTELLARATION_REVISION, f),
            columns=_RESULT_COLUMNS,
        )
        for f in result_files
    )
    df = df[
        df["benchmark/variable_shape_track"].fillna(False).astype(bool)
        & df["desc_coilset_id"].notna()
    ].reset_index(drop=True)
    print(f"[{split}] {len(df)} rows with a DESC coilset in the variable_shape track")

    # ---- coilsets -------------------------------------------------------- #
    id_map = pd.read_parquet(
        fetch(
            COILSTELLARATION_REPO,
            COILSTELLARATION_REVISION,
            "coilsets/id_to_file_map.parquet",
        )
    ).set_index("id")["path"]
    wanted = set(df["desc_coilset_id"])
    row_of = {cid: i for i, cid in enumerate(df["desc_coilset_id"])}
    n = len(df)
    coefs = np.zeros((n, MAX_COILS, 3, N_MODES), np.float32)
    currents = np.zeros((n, MAX_COILS), np.float32)
    found = np.zeros(n, bool)
    for part in sorted(set(id_map.reindex(list(wanted)).dropna())):
        pf = pq.ParquetFile(fetch(COILSTELLARATION_REPO, COILSTELLARATION_REVISION, part))
        for batch in pf.iter_batches(batch_size=4096, columns=["id", "json"]):
            ids = batch.column("id").to_pylist()
            keep = [j for j, cid in enumerate(ids) if cid in wanted]
            if not keep:
                continue
            blobs = batch.column("json")
            for j in keep:
                c = json.loads(blobs[j].as_py())
                i = row_of[ids[j]]
                xyz = np.stack(
                    [
                        _pad_modes(np.asarray(c[k], np.float64))
                        for k in ("coil_x_n", "coil_y_n", "coil_z_n")
                    ],
                    axis=1,
                )  # [C, 3, modes]
                nc = xyz.shape[0]
                if nc > MAX_COILS or not c["is_stellarator_symmetric"]:
                    continue
                coefs[i, :nc] = xyz
                currents[i, :nc] = c["currents"]
                found[i] = nc == df.at[i, "reqs/n_coils_per_half_period"]
        print(f"  read {part}: {found.sum()}/{n} coilsets")

    # ---- boundaries ------------------------------------------------------ #
    con_files = sorted(
        f
        for f in list_repo_files(
            CONSTELLARATION_REPO, repo_type="dataset", revision=CONSTELLARATION_REVISION
        )
        if f.startswith("data/") and f.endswith(".parquet")
    )
    boundary_ids = sorted(set(df["constellaration_boundary_id"]))
    code_of = {b: i for i, b in enumerate(boundary_ids)}
    b_r = np.zeros((len(boundary_ids), *BOUNDARY_SHAPE), np.float32)
    b_z = np.zeros_like(b_r)
    b_ok = np.zeros(len(boundary_ids), bool)
    for f in con_files:
        table = pq.read_table(
            fetch(CONSTELLARATION_REPO, CONSTELLARATION_REVISION, f),
            columns=["plasma_config_id", "boundary.json"],
            filters=[("plasma_config_id", "in", boundary_ids)],
        ).to_pydict()
        for bid, blob in zip(table["plasma_config_id"], table["boundary.json"]):
            b = json.loads(blob)
            r, z = np.asarray(b["r_cos"]), np.asarray(b["z_sin"])
            if r.shape != BOUNDARY_SHAPE or not b.get("is_stellarator_symmetric", True):
                continue
            b_r[code_of[bid]], b_z[code_of[bid]], b_ok[code_of[bid]] = r, z, True
    bcode = df["constellaration_boundary_id"].map(code_of).to_numpy()
    keep = found & b_ok[bcode]
    print(f"  boundaries: {b_ok.sum()}/{len(boundary_ids)}; keeping {keep.sum()} rows")

    kmin = df["desc_metrics/normalized_coil_curvatures/min"].to_numpy()
    kmax = df["desc_metrics/normalized_coil_curvatures/max"].to_numpy()
    req = np.stack(
        [
            df["desc_metrics/normalized_coil_to_coil_min_distances/min"].to_numpy(),
            df["desc_metrics/normalized_coil_to_plasma_min_distances/min"].to_numpy(),
            np.maximum(kmax, -kmin),  # curvature is signed by convexity in the table
            df["desc_metrics/normalized_field_error/max"].to_numpy(),
        ],
        axis=1,
    ).astype(np.float32)
    keep &= np.isfinite(req).all(axis=1)
    stratum = (
        df["benchmark/stratification"]
        .map({s: i for i, s in enumerate(STRATA)})
        .fillna(-1)
        .to_numpy(np.int8)
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        r_cos=b_r[bcode][keep],
        z_sin=b_z[bcode][keep],
        req=req[keep],
        nfp=df["boundary.n_field_periods"].to_numpy(np.int64)[keep],
        nc=df["reqs/n_coils_per_half_period"].to_numpy(np.int64)[keep],
        coefs=coefs[keep],
        currents=currents[keep],
        stratum=stratum[keep],
        fixed_track=df["benchmark/fixed_shape_track"].fillna(False).to_numpy(bool)[keep],
        clean=df["baseline_labels/meets_relative_error_thresholds"]
        .fillna(False)
        .to_numpy(bool)[keep],
        fe_mean=df["desc_metrics/normalized_field_error/mean"].to_numpy(np.float32)[keep],
        boundary_id=df["constellaration_boundary_id"].to_numpy(str)[keep],
        coilset_id=df["desc_coilset_id"].to_numpy(str)[keep],
    )
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")
    return out_path


def load_cache(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def holdout_mask(boundary_ids: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    """Rows whose *boundary* falls in the holdout; stable across runs and machines."""
    uniq, inverse = np.unique(boundary_ids, return_inverse=True)
    # Salted: an unsalted md5 of the id is how the official train/eval split was
    # drawn, so every training boundary sits above its 5% cut.
    u = np.array(
        [
            int(hashlib.md5(f"coilstell-holdout:{b}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            for b in uniq
        ]
    )
    return (u < fraction)[inverse]
