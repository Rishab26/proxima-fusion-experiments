"""Differentiable PyTorch replica of the four CoilStellaration benchmark metrics.

The official scorer (``coilstellaration.metrics_utils_v2``) evaluates, with DESC,

1. min normalized coil-coil distance      (lower bound)
2. min normalized coil-plasma distance    (lower bound)
3. max normalized coil curvature          (upper bound)
4. max normalized field error |B.n|/|B|   (upper bound, vacuum field of the coils)

All four are closed-form functions of the boundary Fourier coefficients, the coil
Fourier coefficients and the coil currents, so they can be written in a few
hundred lines of batched tensor code and used directly as a training loss.

Conventions (identical to the benchmark's):

* Boundary: ``R(t, p) = sum_mn r_cos[m, n] cos(m t - NFP n p)`` and
  ``Z(t, p) = sum_mn z_sin[m, n] sin(m t - NFP n p)`` with ``m = 0..M`` and
  ``n = -N..N`` (array shape ``[M + 1, 2 N + 1]``).
* Coils: DESC ``FourierXYZCoil`` layout ``[sin(K) .. sin(1), const, cos(1) .. cos(K)]``,
  only the unique coils of one half field period are stored.
* Lengths are normalized by the minor radius ``a = sqrt(mean cross-section area / pi)``.

Every function takes a leading batch dimension; a batch must share one
``(n_field_periods, n_coils)`` shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

MU0_OVER_4PI = 1e-7


# --------------------------------------------------------------------------- #
# Plasma boundary
# --------------------------------------------------------------------------- #
def _boundary_basis(n_pol: int, n_tor_modes: int, nfp: int, theta, phi):
    """cos/sin tables for the poloidal (m) and toroidal (n) factors."""
    m = torch.arange(n_pol, dtype=theta.dtype, device=theta.device)
    n_max = (n_tor_modes - 1) // 2
    n = torch.arange(-n_max, n_max + 1, dtype=theta.dtype, device=theta.device)
    mt = theta[:, None] * m[None, :]  # [T, M]
    np_ = phi[:, None] * (nfp * n)[None, :]  # [P, N]
    return m, nfp * n, torch.cos(mt), torch.sin(mt), torch.cos(np_), torch.sin(np_)


def surface(r_cos, z_sin, nfp: int, theta, phi):
    """Boundary positions and (unnormalized, area-weighted) normals.

    Args:
        r_cos, z_sin: ``[B, M + 1, 2 N + 1]``.
        theta: ``[T]`` poloidal angles. phi: ``[P]`` toroidal (cylindrical) angles.

    Returns:
        ``xyz`` ``[B, T, P, 3]`` and ``normal`` ``[B, T, P, 3]`` where
        ``|normal|`` is the area element ``|e_theta x e_phi|``.
    """
    m, nn, cm, sm, cn, sn = _boundary_basis(r_cos.shape[-2], r_cos.shape[-1], nfp, theta, phi)

    def contract(coef, a, b):
        return torch.einsum("bmn,tm,pn->btp", coef, a, b)

    # cos(mt - np) = cm cn + sm sn ; sin(mt - np) = sm cn - cm sn
    R = contract(r_cos, cm, cn) + contract(r_cos, sm, sn)
    Z = contract(z_sin, sm, cn) - contract(z_sin, cm, sn)
    R_t = contract(r_cos, -sm * m, cn) + contract(r_cos, cm * m, sn)
    Z_t = contract(z_sin, cm * m, cn) + contract(z_sin, sm * m, sn)
    R_p = contract(r_cos, sm, cn * nn) - contract(r_cos, cm, sn * nn)
    Z_p = -contract(z_sin, cm, cn * nn) - contract(z_sin, sm, sn * nn)

    cp, sp = torch.cos(phi), torch.sin(phi)
    xyz = torch.stack([R * cp, R * sp, Z], dim=-1)
    e_t = torch.stack([R_t * cp, R_t * sp, Z_t], dim=-1)
    e_p = torch.stack([R_p * cp - R * sp, R_p * sp + R * cp, Z_p], dim=-1)
    normal = torch.linalg.cross(e_t, e_p, dim=-1)
    return xyz, normal


def minor_radius(r_cos, z_sin, nfp: int, n_theta: int = 64, n_phi: int = 32):
    """``a = sqrt(<A> / pi)`` with ``<A>`` the toroidally averaged cross-section area."""
    dt, dev = r_cos.dtype, r_cos.device
    theta = torch.arange(n_theta, dtype=dt, device=dev) * (2 * math.pi / n_theta)
    phi = torch.arange(n_phi, dtype=dt, device=dev) * (2 * math.pi / nfp / n_phi)
    m, _, cm, sm, cn, sn = _boundary_basis(r_cos.shape[-2], r_cos.shape[-1], nfp, theta, phi)
    Z = torch.einsum("bmn,tm,pn->btp", z_sin, sm, cn) - torch.einsum(
        "bmn,tm,pn->btp", z_sin, cm, sn
    )
    R_t = torch.einsum("bmn,tm,pn->btp", r_cos, -sm * m, cn) + torch.einsum(
        "bmn,tm,pn->btp", r_cos, cm * m, sn
    )
    area = (Z * R_t).sum(dim=1).abs() * (2 * math.pi / n_theta)  # [B, P]
    return torch.sqrt(area.mean(dim=1) / math.pi)


# --------------------------------------------------------------------------- #
# Coils
# --------------------------------------------------------------------------- #
def coil_basis(n_modes: int, n_points: int, dtype, device, offset: float = 0.0):
    """Fourier basis ``F`` and its first two derivatives, each ``[S, n_modes]``."""
    K = (n_modes - 1) // 2
    s = (torch.arange(n_points, dtype=dtype, device=device) + offset) * (2 * math.pi / n_points)
    k_sin = torch.arange(K, 0, -1, dtype=dtype, device=device)
    k_cos = torch.arange(1, K + 1, dtype=dtype, device=device)
    one = torch.ones(n_points, 1, dtype=dtype, device=device)
    zero = torch.zeros_like(one)
    ss, cs = torch.sin(s[:, None] * k_sin), torch.cos(s[:, None] * k_sin)
    sc, cc = torch.sin(s[:, None] * k_cos), torch.cos(s[:, None] * k_cos)
    F = torch.cat([ss, one, cc], dim=1)
    dF = torch.cat([cs * k_sin, zero, -sc * k_cos], dim=1)
    ddF = torch.cat([-ss * k_sin**2, zero, -cc * k_cos**2], dim=1)
    return F, dF, ddF


def coil_curves(coefs, n_points: int, offset: float = 0.0):
    """Unique-coil positions and derivatives.

    Args:
        coefs: ``[B, C, 3, n_modes]`` (x, y, z coefficient rows).

    Returns:
        ``x, dx, ddx`` each ``[B, C, S, 3]`` (derivatives w.r.t. the curve parameter).
    """
    F, dF, ddF = coil_basis(coefs.shape[-1], n_points, coefs.dtype, coefs.device, offset)
    x = torch.einsum("bcdk,sk->bcsd", coefs, F)
    dx = torch.einsum("bcdk,sk->bcsd", coefs, dF)
    ddx = torch.einsum("bcdk,sk->bcsd", coefs, ddF)
    return x, dx, ddx


def expand_symmetry(x, dx, currents, nfp: int):
    """Unique coils -> the full coilset (stellarator symmetry, then NFP rotations).

    The stellarator-symmetric partner of a coil is its rotation by pi about the
    x-axis, ``(x, y, z) -> (x, -y, -z)``, carrying the opposite current so that the
    toroidal field keeps its direction.

    Returns ``x, dx`` ``[B, 2 NFP C, S, 3]`` and ``currents`` ``[B, 2 NFP C]``.
    """
    flip = x.new_tensor([1.0, -1.0, -1.0])
    xs = torch.cat([x, x * flip], dim=1)
    dxs = torch.cat([dx, dx * flip], dim=1)
    cur = torch.cat([currents, -currents], dim=1)
    out_x, out_dx = [], []
    for k in range(nfp):
        ang = 2 * math.pi * k / nfp
        c, s = math.cos(ang), math.sin(ang)
        rot = x.new_tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        out_x.append(xs @ rot.T)
        out_dx.append(dxs @ rot.T)
    return torch.cat(out_x, dim=1), torch.cat(out_dx, dim=1), cur.repeat(1, nfp)


def curvature(dx, ddx):
    """Unsigned curvature ``|x' x x''| / |x'|^3``, ``[B, C, S]``."""
    cross = torch.linalg.cross(dx, ddx, dim=-1)
    speed = dx.norm(dim=-1).clamp_min(1e-12)
    return cross.norm(dim=-1) / speed**3


def biot_savart(points, x, dx, currents, chunk: int = 4096):
    """Field of filamentary coils.

    Args:
        points: ``[B, P, 3]``. x, dx: ``[B, C, S, 3]``. currents: ``[B, C]``.

    Returns: ``B`` ``[B, P, 3]`` in tesla.
    """
    S = x.shape[2]
    src = x.flatten(1, 2)  # [B, C S, 3]
    # I * dl, with the uniform-parameter quadrature weight.
    idl = (dx * currents[:, :, None, None]).flatten(1, 2) * (2 * math.pi / S)
    out = []
    for start in range(0, points.shape[1], chunk):
        p = points[:, start : start + chunk]
        r = p[:, :, None, :] - src[:, None, :, :]  # [B, p, CS, 3]
        inv_r3 = r.square().sum(-1).clamp_min(1e-20).pow(-1.5)
        cross = torch.linalg.cross(idl[:, None].expand_as(r), r, dim=-1)
        out.append((cross * inv_r3[..., None]).sum(dim=2))
    return MU0_OVER_4PI * torch.cat(out, dim=1)


# --------------------------------------------------------------------------- #
# The four benchmark metrics
# --------------------------------------------------------------------------- #
@dataclass
class Metrics:
    """Achieved metrics, each ``[B]``; ``field_error`` is the ``[B, T, P]`` map."""

    coil_coil: torch.Tensor
    coil_plasma: torch.Tensor
    curvature: torch.Tensor
    field_error_max: torch.Tensor
    field_error_mean: torch.Tensor
    minor_radius: torch.Tensor
    field_error: torch.Tensor

    def as_requirements(self) -> torch.Tensor:
        """``[B, 4]`` in the benchmark's ``RequirementMetrics`` order."""
        return torch.stack(
            [self.coil_coil, self.coil_plasma, self.curvature, self.field_error_max],
            dim=-1,
        )


@dataclass(frozen=True)
class Resolution:
    """Quadrature sizes. ``OFFICIAL`` mirrors the scorer; ``TRAIN`` is a cheap proxy."""

    n_theta: int = 162  # field-error grid; DESC's symmetric grid is half-step shifted
    n_phi: int = 161  # per field period
    theta_shift: float = 0.5
    n_coil: int = 401  # points per coil (Biot-Savart, distances, curvature)
    n_dist_theta: int = 161
    n_dist_phi: int = 161  # per field period, for the coil-plasma distance


OFFICIAL = Resolution()
"""Reproduces the dataset's stored DESC metrics to ~1e-14 relative error."""
TRAIN = Resolution(n_theta=24, n_phi=16, n_coil=48, n_dist_theta=24, n_dist_phi=12)


def _grid(n: int, period: float, dtype, device, offset: float = 0.0):
    return (torch.arange(n, dtype=dtype, device=device) + offset) * (period / n)


def evaluate(
    r_cos,
    z_sin,
    coefs,
    currents,
    nfp: int,
    res: Resolution = OFFICIAL,
    offsets: tuple[float, float, float] = (0.0, 0.0, 0.0),
    chunk: int = 4096,
) -> Metrics:
    """All four metrics for a batch of ``(boundary, coilset)`` pairs.

    Args:
        r_cos, z_sin: ``[B, M + 1, 2 N + 1]``.
        coefs: ``[B, C, 3, n_modes]`` unique-coil Fourier coefficients.
        currents: ``[B, C]`` amperes.
        offsets: fractional shifts of the (theta, phi, coil) grids; randomizing
            them during training stops the model from fitting one fixed grid.
    """
    dt, dev = coefs.dtype, coefs.device
    two_pi = 2 * math.pi
    a = minor_radius(r_cos, z_sin, nfp)

    x, dx, ddx = coil_curves(coefs, res.n_coil, offsets[2])
    full_x, full_dx, full_cur = expand_symmetry(x, dx, currents, nfp)

    # 3. curvature
    kappa = curvature(dx, ddx).flatten(1).amax(dim=1) * a

    # 1. coil-coil: each unique coil against every *other* coil of the full set.
    C = x.shape[1]
    d = torch.cdist(x.flatten(1, 2), full_x.flatten(1, 2))  # [B, C S, Call S]
    d = d.view(d.shape[0], C, res.n_coil, full_x.shape[1], res.n_coil)
    same = torch.eye(C, full_x.shape[1], dtype=torch.bool, device=dev)
    d = d.masked_fill(same[None, :, None, :, None], float("inf"))
    cc = d.flatten(1).amin(dim=1) / a

    # 2. coil-plasma: unique coils against the whole torus surface.
    th = _grid(res.n_dist_theta, two_pi, dt, dev, offsets[0])
    ph = _grid(res.n_dist_phi * nfp, two_pi, dt, dev, offsets[1])
    surf_all, _ = surface(r_cos, z_sin, nfp, th, ph)
    cp = torch.cdist(x.flatten(1, 2), surf_all.flatten(1, 2)).flatten(1).amin(1) / a

    # 4. field error on one field period.
    th = _grid(res.n_theta, two_pi, dt, dev, offsets[0] + res.theta_shift)
    ph = _grid(res.n_phi, two_pi / nfp, dt, dev, offsets[1])
    pts, normal = surface(r_cos, z_sin, nfp, th, ph)
    B = biot_savart(pts.flatten(1, 2), full_x, full_dx, full_cur, chunk=chunk)
    area = normal.flatten(1, 2).norm(dim=-1)
    unit_n = normal.flatten(1, 2) / area[..., None]
    err = (B * unit_n).sum(-1).abs() / B.norm(dim=-1).clamp_min(1e-20)
    fe_mean = err.mean(dim=1)  # the dataset stores the plain node mean
    return Metrics(
        coil_coil=cc,
        coil_plasma=cp,
        curvature=kappa,
        field_error_max=err.amax(dim=1),
        field_error_mean=fe_mean,
        minor_radius=a,
        field_error=err.view(-1, res.n_theta, res.n_phi),
    )


# --------------------------------------------------------------------------- #
# Benchmark score
# --------------------------------------------------------------------------- #
TOLERANCES = (0.10, 0.10, 0.10, 0.25)
"""alpha_i for (coil-coil, coil-plasma, curvature, field error)."""
LOWER_BOUND = (True, True, False, False)
STRICT_TOL = 1e-3


def violations(achieved, target, floor: float = 1e-6):
    """Normalized violations ``v_i >= 0``; both arguments ``[B, 4]``."""
    sign = achieved.new_tensor([1.0 if lb else -1.0 for lb in LOWER_BOUND])
    return torch.relu(sign * (target - achieved) / target.abs().clamp_min(floor))


def score(achieved, target):
    """Benchmark instance score ``S`` (geometric mean) and strict feasibility."""
    v = violations(achieved, target)
    alpha = achieved.new_tensor(TOLERANCES)
    s = torch.exp(-(v / alpha).mean(dim=-1))
    return s, (v <= STRICT_TOL).all(dim=-1), v
