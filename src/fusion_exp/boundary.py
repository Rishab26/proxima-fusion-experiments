"""
3D plasma boundary reconstruction from Fourier coefficients.

Stellarator plasma boundaries are described using a truncated Fourier series
in two angles:
  - θ (theta): poloidal angle — goes around the small cross-section
  - φ (phi): toroidal angle — goes around the big torus axis

The VMEC convention for a stellarator-symmetric boundary is:
    R(θ, φ) = Σ_{m=0}^{mpol} Σ_{n=-ntor}^{ntor}  r_cos[m,n] · cos(m·θ - n·nfp·φ)
    Z(θ, φ) = Σ_{m=0}^{mpol} Σ_{n=-ntor}^{ntor}  z_sin[m,n] · sin(m·θ - n·nfp·φ)

Then the 3D Cartesian coordinates are:
    x = R · cos(φ),   y = R · sin(φ),   z = Z

The number of field periods (nfp) sets the toroidal symmetry:
  nfp=1 → no toroidal symmetry (full torus)
  nfp=4 → 4-fold symmetry (like W7-X which has nfp=5)
"""

from __future__ import annotations

import numpy as np


def infer_mode_shape(flat_length: int) -> tuple[int, int]:
    """
    Infer (mpol+1, 2*ntor+1) from a flattened array length.
    Tries common truncation levels used in stellarator design.
    """
    # Common (mpol, ntor) pairs used in practice
    candidates = [
        (5, 5), (4, 4), (6, 6), (5, 4), (4, 5), (6, 5), (5, 6),
        (7, 7), (8, 8), (5, 3), (4, 3), (3, 3), (6, 4), (4, 6),
        (9, 9), (10, 10), (5, 2), (4, 2), (3, 2), (6, 7), (7, 6),
    ]
    for mpol, ntor in candidates:
        rows = mpol + 1
        cols = 2 * ntor + 1
        if rows * cols == flat_length:
            return rows, cols

    # Fallback: find integer factorization closest to square
    best = (1, flat_length)
    for r in range(1, int(flat_length**0.5) + 1):
        if flat_length % r == 0:
            best = (r, flat_length // r)
    return best


def reconstruct_boundary(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    n_field_periods: int = 1,
    n_theta: int = 64,
    n_phi: int = 128,
    full_torus: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct the 3D plasma boundary surface from Fourier coefficients.

    Args:
        r_cos: Cosine coefficients for R. Shape (mpol+1, 2*ntor+1) or flat.
               Indexed as r_cos[m, n+ntor] for mode (m, n).
        z_sin: Sine coefficients for Z. Same shape as r_cos.
        n_field_periods: Number of toroidal field periods (nfp). Sets symmetry.
        n_theta: Number of poloidal grid points (resolution of cross-section)
        n_phi: Number of toroidal grid points (resolution around the torus)
        full_torus: If True, show full torus (2π); if False, show one field period (2π/nfp)

    Returns:
        x, y, z: 3D Cartesian coordinate arrays, each shape (n_phi, n_theta)
    """
    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)

    # Reshape if flattened
    if r_cos.ndim == 1:
        shape = infer_mode_shape(len(r_cos))
        r_cos = r_cos.reshape(shape)
        z_sin = z_sin.reshape(shape)

    n_m, n_n = r_cos.shape        # (mpol+1, 2*ntor+1)
    ntor = (n_n - 1) // 2        # max toroidal mode number

    # Angle grids
    phi_end = 2 * np.pi if full_torus else 2 * np.pi / n_field_periods
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    phi = np.linspace(0, phi_end, n_phi, endpoint=not full_torus)
    THETA, PHI = np.meshgrid(theta, phi)

    R = np.zeros_like(THETA)
    Z = np.zeros_like(THETA)

    # Sum over all Fourier modes
    for m in range(n_m):
        for n_idx in range(n_n):
            n = n_idx - ntor    # actual toroidal mode number (negative to positive)
            angle = m * THETA - n * n_field_periods * PHI
            R += r_cos[m, n_idx] * np.cos(angle)
            Z += z_sin[m, n_idx] * np.sin(angle)

    # Cylindrical → Cartesian
    x = R * np.cos(PHI)
    y = R * np.sin(PHI)
    return x, y, Z


def get_cross_section(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    n_field_periods: int,
    phi: float = 0.0,
    n_theta: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the R-Z cross-section of the boundary at a fixed toroidal angle φ.

    Args:
        r_cos, z_sin: Fourier coefficients
        n_field_periods: Number of field periods
        phi: Toroidal angle in radians
        n_theta: Number of poloidal points

    Returns:
        R, Z arrays of shape (n_theta,) — the cross-section contour
    """
    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)

    if r_cos.ndim == 1:
        shape = infer_mode_shape(len(r_cos))
        r_cos = r_cos.reshape(shape)
        z_sin = z_sin.reshape(shape)

    n_m, n_n = r_cos.shape
    ntor = (n_n - 1) // 2
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

    R = np.zeros_like(theta)
    Z = np.zeros_like(theta)

    for m in range(n_m):
        for n_idx in range(n_n):
            n = n_idx - ntor
            angle = m * theta - n * n_field_periods * phi
            R += r_cos[m, n_idx] * np.cos(angle)
            Z += z_sin[m, n_idx] * np.sin(angle)

    return R, Z


def make_plotly_surface(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    n_field_periods: int = 1,
    n_theta: int = 60,
    n_phi: int = 120,
    colorscale: str = "Plasma",
    opacity: float = 0.85,
    full_torus: bool = True,
) -> "go.Figure":
    """
    Create an interactive Plotly 3D figure of the plasma boundary.

    The color represents the toroidal angle φ, giving a visual sense
    of how the cross-section shape changes around the torus.
    """
    import plotly.graph_objects as go

    x, y, z = reconstruct_boundary(
        r_cos, z_sin, n_field_periods, n_theta=n_theta, n_phi=n_phi, full_torus=full_torus
    )

    # Color by toroidal angle
    phi_end = 2 * np.pi if full_torus else 2 * np.pi / n_field_periods
    phi = np.linspace(0, phi_end, n_phi, endpoint=not full_torus)
    color_vals = np.tile(phi[:, None], (1, n_theta))

    surf = go.Surface(
        x=x, y=y, z=z,
        surfacecolor=color_vals,
        colorscale=colorscale,
        opacity=opacity,
        showscale=False,
        lighting={"ambient": 0.6, "diffuse": 0.8, "specular": 0.3, "roughness": 0.5},
    )

    fig = go.Figure(data=[surf])
    fig.update_layout(
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="data",
            bgcolor="rgb(10, 10, 20)",
            xaxis=dict(gridcolor="rgba(255,255,255,0.1)", showbackground=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.1)", showbackground=False),
            zaxis=dict(gridcolor="rgba(255,255,255,0.1)", showbackground=False),
        ),
        paper_bgcolor="rgb(10, 10, 20)",
        margin=dict(l=0, r=0, t=0, b=0),
        height=500,
    )
    return fig


def make_cross_section_figure(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    n_field_periods: int,
    n_phi_sections: int = 6,
) -> "go.Figure":
    """
    Plot R-Z cross-sections at multiple toroidal angles, showing how the
    plasma shape varies around the torus.
    """
    import plotly.graph_objects as go

    phi_range = 2 * np.pi / n_field_periods
    phis = np.linspace(0, phi_range, n_phi_sections, endpoint=False)

    colors = [
        f"hsl({int(360 * i / n_phi_sections)}, 80%, 60%)"
        for i in range(n_phi_sections)
    ]
    traces = []
    for i, phi in enumerate(phis):
        R, Z = get_cross_section(r_cos, z_sin, n_field_periods, phi=phi)
        R = np.append(R, R[0])  # close the contour
        Z = np.append(Z, Z[0])
        deg = np.degrees(phi)
        traces.append(go.Scatter(
            x=R, y=Z,
            mode="lines",
            name=f"φ = {deg:.0f}°",
            line=dict(color=colors[i], width=2),
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        xaxis_title="R (m) — distance from torus axis",
        yaxis_title="Z (m) — vertical height",
        yaxis_scaleanchor="x",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=20, t=40, b=40),
        height=420,
        paper_bgcolor="rgb(15, 15, 25)",
        plot_bgcolor="rgb(20, 20, 35)",
        font=dict(color="white"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.1)", color="white"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.1)", color="white"),
    )
    return fig
