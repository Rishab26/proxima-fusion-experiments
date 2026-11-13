"""Modal jobs for the CoilStellaration benchmark: data cache, GPU training, export.

One-time setup (on your machine):

    uv sync
    uv run modal setup            # opens a browser to link your Modal account

Then, from the repository root:

    # 1. Build the training cache on Modal (3.3 GB of downloads, ~10 min, CPU only).
    uv run modal run modal_jobs/coilstell_app.py::prepare

    # 2. Train on a GPU. `--run` names the output folder on the volume.
    uv run modal run --detach modal_jobs/coilstell_app.py::train --run v1

    # 3. Export `model.onnx`, check the contract, score the holdout at the
    #    official resolution.
    uv run modal run modal_jobs/coilstell_app.py::export --run v1

    # 4. Fetch the file to submit.
    uv run modal volume get coilstellaration runs/v1/model.onnx model.onnx

Everything is stored on the Modal volume `coilstellaration`:
`cache/train.npz`, `runs/<run>/{best.pt,last.pt,model.onnx,holdout_scores.json}`.

Pick the GPU with the environment variable COILSTELL_GPU (default `A10G`;
`L4` is cheaper, `A100` or `H100` faster).
"""

import os
from pathlib import Path

import modal

app = modal.App("coilstellaration")
volume = modal.Volume.from_name("coilstellaration", create_if_missing=True)
VOL = "/vol"
GPU = os.environ.get("COILSTELL_GPU", "A10G")
PACKAGE = Path(__file__).resolve().parent.parent / "src" / "coilstell"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "numpy>=2.0",
        "pandas>=2.2",
        "pyarrow>=17",
        "huggingface_hub>=0.26",
        "onnx>=1.17",
        "onnxruntime>=1.20",
    )
    .env({"HF_HOME": f"{VOL}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(PACKAGE), "/root/coilstell")
)


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=24_000, timeout=2 * 3600)
def prepare_remote(split: str = "train"):
    from coilstell import data

    data.build_cache(f"{VOL}/cache/{split}.npz", split)
    volume.commit()


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, cpu=4, memory=24_000, timeout=20 * 3600)
def train_remote(run: str, overrides: dict):
    import torch

    from coilstell.model import ModelConfig
    from coilstell.train import TrainConfig, train

    model_keys = {"width", "depth", "dropout"}
    cfg = TrainConfig(
        model=ModelConfig(**{k: v for k, v in overrides.items() if k in model_keys}),
        **{k: v for k, v in overrides.items() if k not in model_keys},
    )
    print(torch.cuda.get_device_name(0), cfg)
    train(f"{VOL}/cache/train.npz", f"{VOL}/runs/{run}", cfg, on_eval=volume.commit)
    volume.commit()


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, cpu=4, memory=24_000, timeout=6 * 3600)
def export_remote(run: str, n_rows: int, checkpoint: str):
    import json

    import numpy as np

    from coilstell import data, export_onnx, physics
    from coilstell.model import load_checkpoint
    from coilstell.train import evaluate_rows, summarize

    run_dir = Path(VOL) / "runs" / run
    net = load_checkpoint(run_dir / checkpoint)
    path = export_onnx.export(net, run_dir / "model.onnx")
    problems = export_onnx.check(path, net)
    print(f"{path}: {path.stat().st_size / 2**20:.1f} MiB; contract problems: {problems or 'none'}")

    d = data.load_cache(f"{VOL}/cache/train.npz")
    rows = np.flatnonzero(data.holdout_mask(d["boundary_id"]))
    if n_rows:
        rows = np.random.default_rng(0).choice(rows, size=min(n_rows, len(rows)), replace=False)
    score, strict, _ = evaluate_rows(
        net.cuda(), d, rows, "cuda", res=physics.OFFICIAL, batch_size=2, budget=4e7
    )
    result = {"all": summarize(score, strict, d["stratum"][rows]), "n": len(rows)}
    fixed = d["fixed_track"][rows]
    result["fixed_shape"] = summarize(score[fixed], strict[fixed], d["stratum"][rows][fixed])
    (run_dir / "holdout_scores.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    volume.commit()


@app.local_entrypoint()
def prepare(split: str = "train"):
    prepare_remote.remote(split)


@app.local_entrypoint()
def train(
    run: str = "v1",
    steps: int = 30_000,
    batch_size: int = 256,
    lr: float = 3e-4,
    width: int = 1024,
    depth: int = 6,
    margin_field: float = 0.15,
    seed: int = 0,
):
    train_remote.remote(
        run,
        {
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "width": width,
            "depth": depth,
            "margin_field": margin_field,
            "seed": seed,
        },
    )


@app.local_entrypoint()
def export(run: str = "v1", n_rows: int = 1000, checkpoint: str = "best.pt"):
    export_remote.remote(run, n_rows, checkpoint)
