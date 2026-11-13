"""Export a trained ``CoilNet`` to the benchmark's ONNX contract, and check the file.

Contract (see the leaderboard's About tab):

* inputs  ``boundary_r_cos``, ``boundary_z_sin`` float32 ``[n_pol, n_tor]``;
  ``requirement_metrics`` float32 ``[4]``; ``n_field_periods`` and
  ``n_coils_per_half_period`` int64 scalars. All raw, no scaling.
* outputs ``coil_x_n``, ``coil_y_n``, ``coil_z_n`` ``[n_coils, 2N+1]`` (DESC layout)
  and ``currents`` ``[n_coils]``.
* ``metadata_props['supported_tracks']`` is ``fixed_shape`` or
  ``fixed_shape,variable_shape``; the file is at most 50 MiB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from coilstell import data
from coilstell.model import CoilNet

INPUT_NAMES = [
    "boundary_r_cos",
    "boundary_z_sin",
    "requirement_metrics",
    "n_field_periods",
    "n_coils_per_half_period",
]
OUTPUT_NAMES = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]
MAX_BYTES = 50 * 1024 * 1024
TRACKS = "fixed_shape,variable_shape"


class Contract(torch.nn.Module):
    """Wraps ``CoilNet`` in the benchmark's unbatched, raw-tensor interface."""

    def __init__(self, net: CoilNet):
        super().__init__()
        self.net = net

    def forward(self, boundary_r_cos, boundary_z_sin, requirement_metrics, nfp, nc):
        m, n = data.BOUNDARY_SHAPE
        coefs, currents = self.net(
            boundary_r_cos.reshape(1, m, n),
            boundary_z_sin.reshape(1, m, n),
            requirement_metrics.reshape(1, 4),
            nfp.reshape(1),
            nc.reshape(1),
        )
        keep = torch.arange(data.MAX_COILS, device=coefs.device) < nc
        idx = torch.nonzero(keep).reshape(-1)
        coefs = coefs[0].index_select(0, idx)
        return coefs[:, 0], coefs[:, 1], coefs[:, 2], currents[0].index_select(0, idx)


def export(net: CoilNet, path: str | Path, tracks: str = TRACKS) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = Contract(net.cpu().eval())
    m, n = data.BOUNDARY_SHAPE
    example = (
        torch.zeros(m, n),
        torch.zeros(m, n),
        torch.tensor([0.4, 0.8, 3.0, 0.05]),
        torch.tensor(3, dtype=torch.int64),
        torch.tensor(5, dtype=torch.int64),
    )
    torch.onnx.export(
        wrapper,
        example,
        str(path),
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={
            "boundary_r_cos": {0: "n_pol", 1: "n_tor"},
            "boundary_z_sin": {0: "n_pol", 1: "n_tor"},
            "coil_x_n": {0: "n_coils"},
            "coil_y_n": {0: "n_coils"},
            "coil_z_n": {0: "n_coils"},
            "currents": {0: "n_coils"},
        },
        opset_version=17,
        dynamo=False,
    )
    proto = onnx.load(str(path))
    del proto.metadata_props[:]
    entry = proto.metadata_props.add()
    entry.key, entry.value = "supported_tracks", tracks
    onnx.save(proto, str(path))
    return path


def check(path: str | Path, net: CoilNet | None = None) -> list[str]:
    """Contract problems of an ONNX file; an empty list means it is submittable.

    With ``net``, also checks that onnxruntime reproduces the PyTorch output.
    """
    import onnx
    import onnxruntime as ort

    path = Path(path)
    problems: list[str] = []
    if path.stat().st_size > MAX_BYTES:
        problems.append(f"file is {path.stat().st_size / 2**20:.1f} MiB (limit 50)")
    proto = onnx.load(str(path))
    meta = {p.key: p.value for p in proto.metadata_props}
    tracks = meta.get("supported_tracks")
    if tracks not in ("fixed_shape", "fixed_shape,variable_shape"):
        problems.append(f"bad supported_tracks metadata: {tracks!r}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names_in = {i.name for i in session.get_inputs()}
    names_out = {o.name for o in session.get_outputs()}
    if not set(INPUT_NAMES) <= names_in:
        problems.append(f"missing inputs: {sorted(set(INPUT_NAMES) - names_in)}")
    if set(OUTPUT_NAMES) != names_out:
        problems.append(f"outputs are {sorted(names_out)}")
    if problems:
        return problems

    rng = np.random.default_rng(0)
    m, n = data.BOUNDARY_SHAPE
    shapes = (
        [(3, 5)]
        if tracks == "fixed_shape"
        else [(a, b) for a in data.NFP_VALUES for b in data.NC_VALUES]
    )
    for nfp, nc in shapes:
        r = np.zeros((m, n), np.float32)
        z = np.zeros((m, n), np.float32)
        r[0, n // 2], r[1, n // 2], z[1, n // 2] = 1.0, 0.15, 0.15
        r += 0.002 * rng.standard_normal((m, n)).astype(np.float32)
        req = np.array([0.4, 0.8, 3.0, 0.05], np.float32)
        feed = {
            "boundary_r_cos": r,
            "boundary_z_sin": z,
            "requirement_metrics": req,
            "n_field_periods": np.asarray(nfp, np.int64),
            "n_coils_per_half_period": np.asarray(nc, np.int64),
        }
        out = dict(zip(OUTPUT_NAMES, session.run(OUTPUT_NAMES, feed)))
        for k in OUTPUT_NAMES[:3]:
            if out[k].ndim != 2 or out[k].shape[0] != nc or out[k].shape[1] % 2 != 1:
                problems.append(f"({nfp},{nc}) {k} has shape {out[k].shape}")
        if out["currents"].shape != (nc,):
            problems.append(f"({nfp},{nc}) currents has shape {out['currents'].shape}")
        if not all(np.isfinite(v).all() for v in out.values()):
            problems.append(f"({nfp},{nc}) non-finite output")
        if net is not None and not problems:
            with torch.no_grad():
                coefs, _ = net.cpu().eval()(
                    torch.from_numpy(r)[None],
                    torch.from_numpy(z)[None],
                    torch.from_numpy(req)[None],
                    torch.tensor([nfp]),
                    torch.tensor([nc]),
                )
            ref = coefs[0, :nc, 0].numpy()
            err = np.abs(out["coil_x_n"] - ref).max()
            if err > 1e-4 * max(1.0, np.abs(ref).max()):
                problems.append(f"({nfp},{nc}) onnxruntime differs from PyTorch by {err:.2e}")
    return problems
