"""Analytic checks of the differentiable metrics and of the ONNX contract."""

import math

import numpy as np
import pytest
import torch

from coilstell import data, physics
from coilstell.model import CoilNet, ModelConfig

torch.set_default_dtype(torch.float64)


def circular_torus(major=1.0, minor=0.15):
    r = torch.zeros(1, *data.BOUNDARY_SHAPE)
    z = torch.zeros(1, *data.BOUNDARY_SHAPE)
    mid = data.BOUNDARY_SHAPE[1] // 2
    r[0, 0, mid], r[0, 1, mid], z[0, 1, mid] = major, minor, minor
    return r, z


def planar_circles(nfp, nc, major=1.0, radius=0.4, current=1e5):
    """``nc`` circular coils in planes of constant toroidal angle, half a field period."""
    coefs = torch.zeros(1, nc, 3, data.N_MODES)
    k = data.FOURIER_ORDER
    for i in range(nc):
        phi = (i + 0.5) * math.pi / nfp / nc
        # centre + radius * (cos(s) e_R + sin(s) e_Z)
        coefs[0, i, 0, k] = major * math.cos(phi)
        coefs[0, i, 1, k] = major * math.sin(phi)
        coefs[0, i, 0, k + 1] = radius * math.cos(phi)
        coefs[0, i, 1, k + 1] = radius * math.sin(phi)
        coefs[0, i, 2, k - 1] = radius
    return coefs, torch.full((1, nc), current)


def test_minor_radius_of_circular_torus():
    r, z = circular_torus(minor=0.2)
    assert physics.minor_radius(r, z, nfp=3).item() == pytest.approx(0.2, rel=1e-12)


def test_curvature_and_coil_plasma_distance_of_circles():
    r, z = circular_torus(minor=0.15)
    coefs, cur = planar_circles(nfp=3, nc=5, radius=0.4)
    m = physics.evaluate(r, z, coefs, cur, nfp=3, res=physics.Resolution(64, 64, 128, 96, 96))
    # curvature of a circle is 1/radius; normalized by the minor radius.
    assert m.curvature.item() == pytest.approx(0.15 / 0.4, rel=1e-9)
    # concentric circles in a poloidal plane: gap = 0.4 - 0.15.
    assert m.coil_plasma.item() == pytest.approx((0.4 - 0.15) / 0.15, rel=2e-3)


def test_toroidal_field_of_many_coils_matches_ampere():
    """N coils around a torus give B_phi = mu0 N I / (2 pi R) on the axis circle."""
    nfp, nc, current = 5, 8, 2e5
    coefs, cur = planar_circles(nfp, nc, radius=0.5, current=current)
    x, dx, _ = physics.coil_curves(coefs, 256)
    full_x, full_dx, full_cur = physics.expand_symmetry(x, dx, cur, nfp)
    assert full_x.shape[1] == 2 * nfp * nc
    points = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    B = physics.biot_savart(points, full_x, full_dx, full_cur)
    expected = 4e-7 * math.pi * (2 * nfp * nc) * current / (2 * math.pi * 1.0)
    b_phi = torch.stack([B[0, 0, 1], -B[0, 1, 0]]).abs()
    assert torch.allclose(b_phi, torch.full((2,), expected), rtol=2e-2)
    # all coils add up toroidally: no cancellation between symmetric partners.
    assert B[0, 0, 0].abs() < 1e-6 * expected


def test_field_error_is_small_for_axisymmetric_case_and_scale_invariant():
    r, z = circular_torus()
    coefs, cur = planar_circles(nfp=4, nc=8, radius=0.45)
    res = physics.Resolution(32, 32, 96, 32, 32)
    m1 = physics.evaluate(r, z, coefs, cur, 4, res=res)
    m2 = physics.evaluate(r, z, coefs, 7.0 * cur, 4, res=res)
    assert m1.field_error_max.item() < 0.02  # only the coil ripple remains
    assert m1.field_error_max.item() == pytest.approx(m2.field_error_max.item(), rel=1e-9)


def test_score_matches_the_benchmark_definition():
    target = torch.tensor([[0.5, 0.8, 3.0, 0.02]])
    exact = target.clone()
    s, strict, v = physics.score(exact, target)
    assert s.item() == 1.0 and bool(strict) and v.sum() == 0
    # 10% short on coil-coil distance, 25% over on field error: s_i = 1/e each.
    worse = torch.tensor([[0.45, 0.8, 3.0, 0.025]])
    s, strict, v = physics.score(worse, target)
    assert not bool(strict)
    assert s.item() == pytest.approx(math.exp(-2 / 4), rel=1e-9)


def test_metrics_are_differentiable():
    r, z = circular_torus()
    coefs, cur = planar_circles(nfp=3, nc=5)
    coefs.requires_grad_(True)
    m = physics.evaluate(r, z, coefs, cur, 3, res=physics.TRAIN)
    (m.field_error_max + m.coil_coil + m.coil_plasma + m.curvature).sum().backward()
    assert torch.isfinite(coefs.grad).all() and coefs.grad.abs().sum() > 0


def test_onnx_export_follows_the_contract(tmp_path):
    pytest.importorskip("onnxruntime")
    from coilstell import export_onnx

    torch.set_default_dtype(torch.float32)
    try:
        net = CoilNet(ModelConfig(width=32, depth=1))
        with torch.no_grad():
            net.out.weight.normal_(std=0.1)
            net.o_mean.normal_()
        path = export_onnx.export(net, tmp_path / "model.onnx")
        assert export_onnx.check(path, net) == []
    finally:
        torch.set_default_dtype(torch.float64)


def test_holdout_is_by_boundary():
    ids = np.array(["a", "b", "a", "c", "b"] * 50)
    mask = data.holdout_mask(ids, fraction=0.5)
    for b in "abc":
        assert len(set(mask[ids == b])) == 1


def test_holdout_fraction_is_respected():
    ids = np.array([f"D{i:05d}" for i in range(4000)])
    assert 0.03 < data.holdout_mask(ids, fraction=0.05).mean() < 0.07
