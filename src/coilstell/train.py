"""Train the direct predictor on the benchmark's own score.

The paper's baselines regress Fourier coefficients (MSE to the reference
coilset). That is a poor proxy: the map from requirements to coils is
one-to-many and the score is extremely sensitive to the field error. Here the
loss is the benchmark's violation measure itself, evaluated on the model's
*own* output with ``coilstell.physics``:

    loss = w_sup * MSE(normalized coefficients)             (warm-up / regularizer)
         + w_phys * sum_i  v_i(margin) / alpha_i            (= -4 log S, with a margin)
         + w_fe  * mean field error / field-error target    (smooth field signal)

``v_i`` are the normalized violations of the four requirements, computed against
targets tightened by a safety margin so that a model that just meets the
training-grid proxy still passes the official, finer grid.

Run locally on a tiny subset for a smoke test, or on a GPU through
``modal_jobs/coilstell_app.py``.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from coilstell import data, physics
from coilstell.model import CoilNet, ModelConfig, save_checkpoint


@dataclass
class TrainConfig:
    steps: int = 30_000
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 500
    # Loss schedule: supervised only, then the physics loss ramps in.
    sup_only_steps: int = 2_000
    phys_ramp_steps: int = 2_000
    w_sup_final: float = 0.02
    w_fe_mean: float = 0.5
    # Safety margins applied to the targets inside the training loss.
    margin_distance: float = 0.03
    margin_curvature: float = 0.03
    margin_field: float = 0.15
    holdout_fraction: float = 0.05
    eval_every: int = 2_000
    eval_rows: int = 1_024
    clean_only: bool = False
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    # Cap on (batch x field points x coil points) per Biot-Savart chunk.
    pair_budget: float = 6e7


# --------------------------------------------------------------------------- #
def to_device(d: dict[str, np.ndarray], rows, device):
    keys = ("r_cos", "z_sin", "req", "nfp", "nc", "coefs", "currents")
    return {k: torch.from_numpy(d[k][rows]).to(device) for k in keys}


class ShapeBatcher:
    """Batches that share one ``(nfp, nc)`` shape, drawn proportionally to its size."""

    def __init__(self, d, rows, batch_size, seed):
        self.rng = np.random.default_rng(seed)
        shape = data.shape_index(d["nfp"][rows], d["nc"][rows])
        self.groups = [rows[shape == s] for s in np.unique(shape)]
        sizes = np.array([len(g) for g in self.groups], float)
        self.p = sizes / sizes.sum()
        self.batch_size = batch_size

    def __call__(self):
        g = self.groups[self.rng.choice(len(self.groups), p=self.p)]
        return self.rng.choice(g, size=min(self.batch_size, len(g)), replace=False)


def chunk_for(batch: int, nfp: int, nc: int, res: physics.Resolution, budget: float):
    sources = 2 * nfp * nc * res.n_coil
    return max(8, int(budget / (batch * sources)))


def physics_loss(coefs, currents, batch, cfg: TrainConfig, res, offsets):
    """Benchmark violations of the model's own coilset; returns loss and metrics."""
    nfp, nc = int(batch["nfp"][0]), int(batch["nc"][0])
    m = physics.evaluate(
        batch["r_cos"],
        batch["z_sin"],
        coefs[:, :nc],
        currents[:, :nc],
        nfp,
        res=res,
        offsets=offsets,
        chunk=chunk_for(len(coefs), nfp, nc, res, cfg.pair_budget),
    )
    achieved = m.as_requirements()
    target = batch["req"]
    scale = target.new_tensor(
        [
            1 + cfg.margin_distance,
            1 + cfg.margin_distance,
            1 - cfg.margin_curvature,
            1 - cfg.margin_field,
        ]
    )
    v = physics.violations(achieved, target * scale)
    alpha = target.new_tensor(physics.TOLERANCES)
    loss = (v / alpha).sum(dim=1).mean()
    loss = loss + cfg.w_fe_mean * (m.field_error_mean / target[:, 3]).mean()
    return loss, achieved


@torch.no_grad()
def evaluate_rows(model, d, rows, device, res=None, batch_size=64, budget=6e7):
    """Benchmark score of the model on cached rows, with the replica physics.

    Returns per-row ``score``, ``strict`` and ``violations`` (numpy arrays, row order).
    """
    res = res or physics.Resolution(
        n_theta=64, n_phi=64, n_coil=128, n_dist_theta=64, n_dist_phi=48
    )
    model.eval()
    shape = data.shape_index(d["nfp"][rows], d["nc"][rows])
    score = np.zeros(len(rows), np.float32)
    strict = np.zeros(len(rows), bool)
    viol = np.zeros((len(rows), 4), np.float32)
    for s in np.unique(shape):
        pos = np.flatnonzero(shape == s)
        for i in range(0, len(pos), batch_size):
            p = pos[i : i + batch_size]
            b = to_device(d, rows[p], device)
            nfp, nc = int(b["nfp"][0]), int(b["nc"][0])
            coefs, cur = model(b["r_cos"], b["z_sin"], b["req"], b["nfp"], b["nc"])
            m = physics.evaluate(
                b["r_cos"].double(),
                b["z_sin"].double(),
                coefs[:, :nc].double(),
                cur[:, :nc].double(),
                nfp,
                res=res,
                chunk=chunk_for(len(p), nfp, nc, res, budget),
            )
            sc, st, v = physics.score(m.as_requirements(), b["req"].double())
            score[p], strict[p], viol[p] = sc.cpu(), st.cpu(), v.cpu()
    return score, strict, viol


def summarize(score, strict, stratum) -> dict[str, float]:
    out = {"strict": float(strict.mean()), "mean": float(score.mean())}
    for i, name in enumerate(data.STRATA):
        sel = stratum == i
        if sel.any():
            out[f"strict/{name}"] = float(strict[sel].mean())
            out[f"mean/{name}"] = float(score[sel].mean())
    return out


# --------------------------------------------------------------------------- #
def train(
    cache_path, out_dir, cfg: TrainConfig | None = None, device=None, log=print, on_eval=None
):
    """Train and return the path of the best checkpoint (by holdout strict feasibility).

    ``on_eval`` is called after every evaluation, once the checkpoints are on disk.
    """
    cfg = cfg or TrainConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = data.load_cache(cache_path)
    hold = data.holdout_mask(d["boundary_id"], cfg.holdout_fraction)
    usable = d["clean"] if cfg.clean_only else np.ones(len(hold), bool)
    train_rows = np.flatnonzero(~hold & usable)
    hold_rows = np.flatnonzero(hold)
    rng = np.random.default_rng(cfg.seed)
    eval_rows = rng.choice(hold_rows, size=min(cfg.eval_rows, len(hold_rows)), replace=False)
    log(f"rows: {len(train_rows)} train, {len(hold_rows)} holdout ({len(eval_rows)} scored)")

    model = CoilNet(cfg.model)
    model.fit_stats(d, train_rows)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: {n_params / 1e6:.1f}M parameters on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_at(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t)) * 0.98 + 0.02

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    batcher = ShapeBatcher(d, train_rows, cfg.batch_size, cfg.seed)
    best, history, t0 = -1.0, [], time.time()

    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0 or step == cfg.steps:
            sc, st, _ = evaluate_rows(model, d, eval_rows, device, budget=cfg.pair_budget)
            summary = summarize(sc, st, d["stratum"][eval_rows])
            history.append({"step": step, **summary})
            log(
                f"[eval step {step}] "
                + " ".join(f"{k}={v:.3f}" for k, v in summary.items())
                + f"  ({time.time() - t0:.0f}s)"
            )
            key = summary["strict"] + 1e-3 * summary["mean"]
            if key > best:
                best = key
                save_checkpoint(
                    out_dir / "best.pt", model, {"train": asdict(cfg), "history": history}
                )
            save_checkpoint(out_dir / "last.pt", model, {"train": asdict(cfg), "history": history})
            if on_eval is not None:
                on_eval()
            if step == cfg.steps:
                break

        model.train()
        batch = to_device(d, batcher(), device)
        y, shape = model.forward_normalized(
            batch["r_cos"], batch["z_sin"], batch["req"], batch["nfp"], batch["nc"]
        )
        nc = int(batch["nc"][0])
        target = model.normalize_target(batch["coefs"], batch["currents"], shape)
        n_coef = data.MAX_COILS * 3 * data.N_MODES
        mask = torch.zeros(y.shape[1], device=device)
        mask[: nc * 3 * data.N_MODES] = 1
        mask[n_coef : n_coef + nc] = 1
        sup = (((y - target) ** 2) * mask).sum(1).mean() / mask.sum()

        ramp = min(1.0, max(0.0, (step - cfg.sup_only_steps) / max(1, cfg.phys_ramp_steps)))
        w_sup = 1.0 + ramp * (cfg.w_sup_final - 1.0)
        loss = w_sup * sup
        if ramp > 0:
            phys_y = y * model.o_std[shape] + model.o_mean[shape]
            coefs = phys_y[:, :n_coef].reshape(-1, data.MAX_COILS, 3, data.N_MODES)
            offsets = tuple(float(u) for u in torch.rand(3))
            phys, _ = physics_loss(coefs, phys_y[:, n_coef:], batch, cfg, physics.TRAIN, offsets)
            loss = loss + ramp * phys
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            log(
                f"step {step} loss={loss.item():.4f} sup={sup.item():.4f}"
                + (f" phys={phys.item():.3f}" if ramp > 0 else "")
                + f" ({(time.time() - t0) / (step + 1):.2f}s/step)"
            )
    return out_dir / "best.pt"


# --------------------------------------------------------------------------- #
def refine(coefs, currents, batch, steps=200, lr=2e-3, cfg: TrainConfig | None = None, res=None):
    """Gradient refinement of predicted coilsets against their own requirements.

    A research tool (PyTorch autograd, not exportable as is): it measures how far
    a warm start is from feasibility, i.e. the head-room an in-graph optimizer
    would have. ``coefs``/``currents`` are the model output for ``batch``.
    """
    cfg = cfg or TrainConfig()
    res = res or physics.Resolution(n_theta=32, n_phi=24, n_coil=64, n_dist_theta=32, n_dist_phi=16)
    nc = int(batch["nc"][0])
    x = coefs[:, :nc].detach().clone().requires_grad_(True)
    # Field error does not depend on the overall current scale; optimize ratios.
    log_i = torch.zeros_like(currents[:, :nc]).requires_grad_(True)
    base_i = currents[:, :nc].detach()
    opt = torch.optim.Adam([x, log_i], lr=lr)
    for _ in range(steps):
        offsets = tuple(float(u) for u in torch.rand(3))
        loss, _ = physics_loss(x, base_i * torch.exp(log_i), batch, cfg, res, offsets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return x.detach(), (base_i * torch.exp(log_i)).detach()
