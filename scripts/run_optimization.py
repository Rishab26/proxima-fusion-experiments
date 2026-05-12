"""
Run classical and surrogate-based optimization for the ConStellaration challenge.

This script demonstrates two optimization strategies:
  1. Classical: Use the constellaration package's built-in optimizers (scipy, ALM)
     - Requires: VMEC++ (libnetcdf-dev), the full constellaration package
     - Speed: ~seconds per evaluation, hundreds of evaluations
  2. Surrogate: Use a trained neural network as a proxy for VMEC++
     - Requires: Trained checkpoint from training.py
     - Speed: milliseconds per evaluation, millions of evaluations

Usage:
  # Classical optimization (requires full constellaration install + libnetcdf-dev):
  uv run python scripts/run_optimization.py --problem geometric --method scipy

  # Surrogate optimization (fast, no VMEC++ needed):
  uv run python scripts/run_optimization.py --problem geometric --method surrogate \
    --checkpoint checkpoints/best_surrogate.pt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import numpy as np
import torch


def run_classical_optimization(problem_name: str, method: str = "scipy"):
    """
    Run classical optimization using the constellaration package's built-in methods.

    The constellaration package provides:
      - SciPy trust-region constrained optimizer
      - Augmented Lagrangian Method (ALM) via NGOpt
      - COBYQA (derivative-free)
    """
    try:
        from constellaration import problems, initial_guess
        from constellaration.optimization import settings as opt_settings
    except ImportError:
        print("ERROR: constellaration package not installed or VMEC++ not available.")
        print("Install libnetcdf-dev and reinstall: sudo apt install libnetcdf-dev && uv sync")
        return

    # Select problem
    problem_map = {
        "geometric": problems.GeometricalProblem,
        "simple_qi": problems.SimpleToBuildQIStellarator,
        "mhd_stable": problems.MHDStableQIStellarator,
    }
    if problem_name not in problem_map:
        raise ValueError(f"Unknown problem: {problem_name}. Choose from {list(problem_map)}")

    problem = problem_map[problem_name]()
    print(f"Problem: {type(problem).__name__}")

    # Initial guess: rotating ellipse (standard starting point)
    print("Generating initial boundary (rotating ellipse)...")
    boundary = initial_guess.generate_rotating_ellipse(n_field_periods=2)

    # Set up optimizer
    if method == "scipy":
        from constellaration.optimization.scipy_minimize_runner import ScipyMinimizeRunner
        print("Running scipy trust-constr optimization...")
        # Each call to the objective runs VMEC++ → ~seconds
        # runner = ScipyMinimizeRunner(problem=problem, settings=...)
        # result = runner.run(boundary)
        print("(Scipy runner API — see optimization_examples/ in the constellaration repo)")

    elif method == "alm":
        from constellaration.optimization.augmented_lagrangian_runner import AugmentedLagrangianRunner
        print("Running Augmented Lagrangian optimization...")

    print("\nFor full working examples, see:")
    print("  https://github.com/proximafusion/constellaration/tree/main/optimization_examples")


def run_surrogate_optimization(
    checkpoint: str,
    target: str = "qi",
    n_restarts: int = 10,
    n_steps: int = 500,
    lr: float = 1e-3,
    n_field_periods: int = 2,
):
    """
    Gradient-based optimization through a trained surrogate model.

    Strategy:
      1. Load checkpoint (model + normalizers)
      2. Parameterize boundary as learnable tensor
      3. Gradient descent to maximize/minimize target metric
      4. Track best result across multiple random restarts
    """
    from fusion_exp.surrogate import ResidualMLP
    from fusion_exp.training import load_checkpoint

    print(f"Loading checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location="cpu")

    input_dim = ckpt["x_norm_mean"].shape[0]
    output_dim = ckpt["y_norm_mean"].shape[0]

    model = ResidualMLP(input_dim=input_dim, output_dim=output_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_mean = ckpt["x_norm_mean"]
    x_std = ckpt["x_norm_std"]
    y_mean = ckpt["y_norm_mean"]
    y_std = ckpt["y_norm_std"]

    # Target direction (maximize QI, minimize elongation, etc.)
    maximize_targets = {"qi", "vacuum_well", "minimum_normalized_magnetic_gradient_scale_length"}
    targets_from_ckpt = ckpt.get("targets", [target])
    if target not in targets_from_ckpt:
        raise ValueError(f"Target '{target}' not in checkpoint targets: {targets_from_ckpt}")

    target_idx = targets_from_ckpt.index(target)
    sign = 1.0 if target in maximize_targets else -1.0

    print(f"{'Maximizing' if sign > 0 else 'Minimizing'} {target} over {n_restarts} restarts...")

    best_val = -float("inf")
    best_x = None
    all_finals = []

    for restart in range(n_restarts):
        # Random initial boundary coefficients (near zero — near-circular)
        x = torch.nn.Parameter(torch.randn(1, input_dim) * 0.05)
        opt = torch.optim.Adam([x], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

        for step in range(n_steps):
            opt.zero_grad()
            # Normalize input
            x_norm = (x - x_mean) / x_std
            # Forward pass through surrogate
            y_norm_pred = model(x_norm)
            # Denormalize output
            y_pred = y_norm_pred * y_std + y_mean
            # Objective: maximize sign * target
            loss = -sign * y_pred[0, target_idx]
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x], 1.0)
            opt.step()
            scheduler.step()

        final_val = sign * (-loss.item())
        all_finals.append(final_val)
        print(f"  Restart {restart+1:2d}/{n_restarts}: {target} = {final_val:.4f}")

        if final_val > best_val:
            best_val = final_val
            best_x = x.detach().clone()

    print(f"\nBest {target}: {best_val:.4f} (mean: {np.mean(all_finals):.4f} ± {np.std(all_finals):.4f})")

    # Save best boundary
    if best_x is not None:
        x_np = best_x.numpy().flatten()
        half = len(x_np) // 2
        r_cos = x_np[:half]
        z_sin = x_np[half:]
        out_path = Path("results") / f"optimized_{target}_{n_field_periods}fp.npz"
        out_path.parent.mkdir(exist_ok=True)
        np.savez(str(out_path), r_cos=r_cos, z_sin=z_sin, n_field_periods=n_field_periods)
        print(f"Saved optimized boundary: {out_path}")

    return best_val, best_x


def main():
    parser = argparse.ArgumentParser(description="ConStellaration optimization")
    parser.add_argument("--problem", default="geometric",
                        choices=["geometric", "simple_qi", "mhd_stable"])
    parser.add_argument("--method", default="surrogate",
                        choices=["scipy", "alm", "surrogate"])
    parser.add_argument("--checkpoint", default="checkpoints/best_surrogate.pt")
    parser.add_argument("--target", default="qi",
                        help="Metric to optimize (for surrogate method)")
    parser.add_argument("--n-restarts", type=int, default=10)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-field-periods", type=int, default=2)
    args = parser.parse_args()

    if args.method in ("scipy", "alm"):
        run_classical_optimization(args.problem, args.method)
    else:
        if not Path(args.checkpoint).exists():
            print(f"Checkpoint not found: {args.checkpoint}")
            print("Train a surrogate first:")
            print("  uv run python -c \"from fusion_exp.training import train; ...\"")
            print("  or: uv run modal run modal_jobs/train.py")
            return
        run_surrogate_optimization(
            checkpoint=args.checkpoint,
            target=args.target,
            n_restarts=args.n_restarts,
            n_steps=args.n_steps,
            lr=args.lr,
            n_field_periods=args.n_field_periods,
        )


if __name__ == "__main__":
    main()
