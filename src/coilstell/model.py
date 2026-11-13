"""Direct coil predictor: (boundary, requirements, shape) -> coilset, one forward pass.

One network serves all 17 ``(n_field_periods, n_coils)`` shapes of the
variable_shape track (and therefore the fixed_shape track too). It always emits
``MAX_COILS`` coil slots; the caller keeps the first ``n_coils``.

The network works in a normalized space: inputs are z-scored, and its output is
de-normalized with a per-shape, per-coefficient mean and standard deviation
taken from the training coilsets. High Fourier modes have a small standard
deviation, so this doubles as spectral scaling, and the per-shape mean already
places coil ``i`` of ``n`` at roughly the right toroidal angle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from coilstell import data

N_SHAPES = len(data.NFP_VALUES) * len(data.NC_VALUES)
N_OUT = data.MAX_COILS * 3 * data.N_MODES + data.MAX_COILS
N_BOUNDARY = 2 * data.BOUNDARY_SHAPE[0] * data.BOUNDARY_SHAPE[1]


@dataclass
class ModelConfig:
    width: int = 1024
    depth: int = 6
    dropout: float = 0.0


class ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(self.drop(torch.nn.functional.gelu(self.fc1(self.norm(x)))))


class CoilNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        n_in = N_BOUNDARY + 4 + N_SHAPES + len(data.NFP_VALUES) + len(data.NC_VALUES)
        self.inp = nn.Linear(n_in, c.width)
        self.blocks = nn.ModuleList(ResBlock(c.width, c.dropout) for _ in range(c.depth))
        self.norm = nn.LayerNorm(c.width)
        self.out = nn.Linear(c.width, N_OUT)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Normalization statistics (filled by `fit_stats`, saved with the weights).
        self.register_buffer("b_mean", torch.zeros(N_BOUNDARY))
        self.register_buffer("b_std", torch.ones(N_BOUNDARY))
        self.register_buffer("r_mean", torch.zeros(4))
        self.register_buffer("r_std", torch.ones(4))
        self.register_buffer("o_mean", torch.zeros(N_SHAPES, N_OUT))
        self.register_buffer("o_std", torch.ones(N_SHAPES, N_OUT))
        self.register_buffer("eye_shape", torch.eye(N_SHAPES))
        self.register_buffer("eye_nfp", torch.eye(len(data.NFP_VALUES)))
        self.register_buffer("eye_nc", torch.eye(len(data.NC_VALUES)))

    # -- normalization ---------------------------------------------------- #
    @staticmethod
    def encode_requirements(req):
        """Bounded encoding of the four targets.

        Field error spans three decades and a few rows carry extreme targets
        (curvature up to 1e8, distances near zero), so curvature and field error
        are fed as clamped logarithms and the distances are clamped.
        """
        return torch.cat(
            [
                req[:, :2].clamp(0.0, 4.0),
                torch.log10(req[:, 2:3].clamp(0.5, 100.0)),
                torch.log10(req[:, 3:4].clamp(1e-4, 1.0)),
            ],
            dim=1,
        )

    @torch.no_grad()
    def fit_stats(self, d: dict[str, np.ndarray], rows: np.ndarray) -> None:
        """Set the normalization buffers from training rows of a cache."""
        boundary = np.concatenate(
            [d["r_cos"][rows].reshape(len(rows), -1), d["z_sin"][rows].reshape(len(rows), -1)],
            axis=1,
        )
        self.b_mean.copy_(torch.from_numpy(boundary.mean(0)))
        self.b_std.copy_(torch.from_numpy(boundary.std(0)).clamp_min(1e-4))
        req = self.encode_requirements(torch.from_numpy(d["req"][rows]))
        self.r_mean.copy_(req.mean(0))
        self.r_std.copy_(req.std(0).clamp_min(1e-4))
        flat = self.flatten_target(
            torch.from_numpy(d["coefs"][rows]), torch.from_numpy(d["currents"][rows])
        )
        shape = data.shape_index(d["nfp"][rows], d["nc"][rows])
        global_std = flat.std(0)
        for s in np.unique(shape):
            x = flat[torch.from_numpy(shape == s)]
            self.o_mean[s] = x.mean(0)
            # Floor the scale so an almost-constant coefficient cannot blow up.
            self.o_std[s] = torch.maximum(x.std(0), 0.05 * global_std).clamp_min(1e-5)

    @staticmethod
    def flatten_target(coefs, currents):
        return torch.cat([coefs.flatten(1), currents], dim=1)

    def normalize_target(self, coefs, currents, shape):
        return (self.flatten_target(coefs, currents) - self.o_mean[shape]) / self.o_std[shape]

    # -- forward ---------------------------------------------------------- #
    def forward_normalized(self, r_cos, z_sin, req, nfp, nc):
        shape = data.shape_index(nfp, nc)
        boundary = torch.cat([r_cos.flatten(1), z_sin.flatten(1)], dim=1)
        x = torch.cat(
            [
                (boundary - self.b_mean) / self.b_std,
                (self.encode_requirements(req) - self.r_mean) / self.r_std,
                self.eye_shape[shape],
                self.eye_nfp[nfp - data.NFP_VALUES[0]],
                self.eye_nc[nc - data.NC_VALUES[0]],
            ],
            dim=1,
        )
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h)), shape

    def forward(self, r_cos, z_sin, req, nfp, nc):
        """Returns ``coefs`` ``[B, 8, 3, 15]`` and ``currents`` ``[B, 8]`` (physical units)."""
        y, shape = self.forward_normalized(r_cos, z_sin, req, nfp, nc)
        y = y * self.o_std[shape] + self.o_mean[shape]
        n_coef = data.MAX_COILS * 3 * data.N_MODES
        coefs = y[:, :n_coef].reshape(-1, data.MAX_COILS, 3, data.N_MODES)
        return coefs, y[:, n_coef:]


def save_checkpoint(path, model: CoilNet, extra: dict | None = None) -> None:
    torch.save(
        {"config": asdict(model.config), "state": model.state_dict(), "extra": extra or {}},
        path,
    )


def load_checkpoint(path, map_location="cpu") -> CoilNet:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = CoilNet(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    return model.eval()
