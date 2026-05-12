"""
fusion_exp: ML experiments for the Proxima Fusion ConStellaration challenge.

The ConStellaration challenge asks us to find plasma boundary shapes (stellarators)
that optimize physics properties like quasi-isodynamicity (QI), which measures how
well a magnetic field confines charged particles.

Key concepts:
  - Boundary: The plasma surface shape, described by Fourier coefficients R(θ,φ) and Z(θ,φ)
  - QI (quasi-isodynamic): A measure of how well the field confines particles (higher = better)
  - Aspect ratio: R_major / R_minor — higher = thinner torus
  - Elongation: How elliptical the cross-section is (closer to 1 = more circular)
  - VMEC++: The physics simulation code that evaluates a boundary's properties

Challenge problems:
  1. GeometricalProblem: Minimize elongation subject to shape constraints
  2. SimpleToBuildQIStellarator: Maximize QI gradient scale length
  3. MHDStableQIStellarator: Multi-objective — QI + compactness + MHD stability
"""
