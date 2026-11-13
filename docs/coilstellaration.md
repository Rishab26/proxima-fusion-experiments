# CoilStellaration: from zero to a submission

A working guide to the benchmark, what the leaderboard looks like today, the
ideas most likely to win, and how to run the code in this repository.

Sources: the paper ([arXiv:2611.12689](https://arxiv.org/abs/2611.12689)), the
[code](https://github.com/proximafusion/coilstellaration), the
[dataset](https://huggingface.co/datasets/proxima-fusion/coilstellaration) and
the public leaderboard results
([`coilstellaration-bench-results`](https://huggingface.co/datasets/proxima-fusion/coilstellaration-bench-results)),
all read on 2026-11-13.

## 1. The physics in ten minutes

**Fusion and stellarators.** A fusion plasma is ~100 million degrees, so it is
held by magnetic fields instead of walls. Charged particles spiral along field
lines; if the field lines stay on nested doughnut-shaped surfaces ("flux
surfaces"), the particles stay in. A *tokamak* gets the necessary twist of the
field lines from a large current in the plasma. A *stellarator* gets it purely
from the 3D shape of external coils: no plasma current, steady state, but the
coils are complicated.

**Two-stage design.**

1. *Stage one, the plasma.* Choose the shape of the outermost flux surface, the
   **plasma boundary**, so that the plasma inside has good confinement (for
   Proxima: quasi-isodynamic, "QI"). The boundary is a torus described by a
   Fourier series,
   `R(θ, φ) = Σ r_cos[m, n] cos(mθ − NFP·n·φ)`, `Z(θ, φ) = Σ z_sin[m, n] sin(mθ − NFP·n·φ)`.
   In this dataset every boundary is a `5 × 9` pair of arrays (`m = 0..4`,
   `n = −4..4`), 90 numbers. `NFP`, the number of **field periods**, is how many
   times the shape repeats around the torus (2 to 5). Stellarator symmetry
   halves each period again. Stage one was the previous challenge
   (ConStellaration).
2. *Stage two, the coils.* Find coils whose field reproduces that boundary.
   **This is the CoilStellaration task.**

**What "reproduces" means.** If the boundary is a flux surface, the field is
tangent to it everywhere: `B · n = 0` (`n` = surface normal). So the quality
measure is the **normalized field error** `|B · n| / |B|` on the boundary; below
about 1% on average is considered good. `B` is the vacuum field of the coils
(Biot–Savart law), nothing else.

**Coils.** Each coil is a closed curve ("filament") with a current. Its shape is
again a Fourier series, `x(s) = Σ X_k f_k(s)` and likewise `y`, `z`, with modes
up to `k = 7`: 15 numbers per coordinate, 45 per coil, plus the current. Only
the coils of one half field period are stored (4 to 8 of them, "`NC`"); the full
machine has `2 · NFP · NC` coils (24 to 80).

**Why it is hard.** The field must be accurate to a percent while the coils obey
engineering limits that pull the other way:

| Requirement | Meaning | Why |
|---|---|---|
| min coil–coil distance `≥ τ₁` | coils must not crowd | magnet size, assembly, forces |
| min coil–plasma distance `≥ τ₂` | room between coil and plasma | blanket, shielding, vessel |
| max coil curvature `≤ τ₃` | no tight bends | superconducting cable limits |
| max field error `≤ τ₄` | reproduce the plasma | confinement |

Distances and curvature are normalized by the plasma minor radius `a`. Far,
smooth, well-separated coils make a worse field; that trade-off is the problem.
Classically it is solved by hours of numerical optimization per design
(REGCOIL for a first guess, then DESC; ~1.4 CPU-hours per coilset here).

## 2. The dataset

| Piece | Size | Content |
|---|---|---|
| `results` (train/eval) | 310 MB | one row per (boundary, requirements) sample: ids, sampled requirements, achieved metrics, track and stratum flags |
| `coilsets` | 2.4 GB | the coil Fourier coefficients and currents (JSON) |
| `requirements` | 85 MB | sampled optimizer inputs |
| `metrics` | 213 GB | full per-grid-point maps; **not needed** |
| `constellaration/data` | 600 MB | the boundaries (separate dataset) |

266,549 samples over 14,496 boundaries; 177,341 have a DESC-optimized coilset.
Train and eval are split **by boundary** (95% / 5%), so eval boundaries are
never seen. 168,576 training rows carry a DESC coilset; 155,850 of them have
all four achieved metrics and are what this repository trains on. A few
percent of rows carry extreme targets (curvature up to 1e8, distances near
zero) where the reference optimization went wrong; they are real instances.

Each benchmark instance is `(boundary, r)` where `r` is **the four metrics a
DESC reference coilset actually achieved** on that boundary. So a feasible
answer always exists (the reference), and "strictly feasible" means "at least
as good as a 500-iteration DESC run on all four numbers at once".

- **Tracks.** `fixed_shape`: `NFP = 3`, `NC = 5` only (2,771 eval instances).
  `variable_shape`: all 17 `(NFP, NC)` shapes (8,058).
- **Strata** by the reference's mean field error: `tight` (median max-error
  target 1.5%), `medium` (4.5%), `loose` (29%; a tenth of them allow ~100%,
  i.e. the field barely matters).

## 3. The score

For each requirement a normalized violation `v_i = max(0, (shortfall) / |τ_i|)`,
a soft score `s_i = exp(−v_i / α_i)` with `α = (0.10, 0.10, 0.10, 0.25)`, and the
instance score `S = (s₁ s₂ s₃ s₄)^(1/4)`. The leaderboard ranks by

1. **strict feasibility**: fraction of instances with every `v_i ≤ 10⁻³`;
2. then mean `S`.

Consequences worth internalizing:

- There is **no reward for beating a target**, only a penalty for missing one.
  Over-satisfying the three geometric targets is free; the whole fight is the
  field error under those constraints.
- The field-error metric is the **maximum** over a `162 × 161` grid, so one hot
  spot fails the instance. Training should attack the max, not the mean.
- `|B·n|/|B|` does not change if all currents are scaled together. Only current
  *ratios* matter.

## 4. The submission

A public Hugging Face model repo with a `model.onnx` (≤ 50 MiB), CPU only,
evaluated once per instance:

- inputs: `boundary_r_cos`, `boundary_z_sin` (`[5, 9]`), `requirement_metrics`
  (`[4]`), `n_field_periods`, `n_coils_per_half_period`;
- outputs: `coil_x_n`, `coil_y_n`, `coil_z_n` (`[NC, 2N+1]`), `currents` (`[NC]`);
- metadata `supported_tracks`.

The whole evaluation (both tracks, 10,829 runs, inference plus DESC scoring)
must finish in **4 hours**. You declare that the model never saw the eval split
for training, tuning or model selection.

## 5. The leaderboard today

The paper's best baselines reach 4.4% strict (fixed) and 3.1% (variable). The
public results are already far beyond that:

| Entry | Kind | fixed strict | variable strict | s / instance |
|---|---|---|---|---|
| `phanerozoic/…-coil-optimizer` (`model.onnx`) | optimizer inside the ONNX graph | **97.6%** | – | 3.4 |
| `phanerozoic/…-coil-optimizer` (`variable.onnx`) | same, all shapes | 85.1% | **82.5%** | 0.6 |
| `phanerozoic/…-direct` (`corrected*.onnx`) | network + learned corrector | 61.8% | 54.0% | 0.06–0.16 |
| `phanerozoic/…-direct` (`model.onnx` / `variable.onnx`) | one forward pass | 48.7% | 44.6% | 0.001–0.004 |
| circles sized to the distance targets | no learning | 16.5% | 11.9% | 0.03 |
| paper baselines | coefficient regression | ≤ 5.1% | ≤ 3.2% | 0.001 |

What that entry does (from its model card): start from a learned first guess
plus the coilsets of the nearest *training* boundaries stored inside the file,
then run a **Levenberg–Marquardt optimizer written as ONNX `Loop`s** on the
coil coefficients against a differentiable replica of the four metrics, and
return plain circles when those already pass.

Two readings of the rules follow, and it is worth asking the organizers which
one they intend to keep (the paper says "single forward pass, no
time-consuming optimization at inference"; the leaderboard accepts and ranks
in-graph optimizers):

- **Open leaderboard**: anything in a 50 MiB ONNX within the time budget. The
  target is 97.6% / 82.5%.
- **Amortized ("direct") models**: no loops. The target is 48.7% / 44.6%
  (61.8% / 54.0% with a learned corrector).

## 6. Ideas to win

Ordered by expected value. The first one is implemented here; the rest are the
roadmap.

1. **Train on the score, not on coefficients** *(implemented)*. All four
   metrics are closed-form in the model's outputs. `coilstell/physics.py`
   reproduces the dataset's stored DESC metrics (to ~1e-14 on the rows checked
   in double precision, within 5e-4 from the float32 cache), on GPU, batched
   and differentiable, so the loss can be the benchmark violation of
   the model's own coilset. Coefficient MSE is only a warm-up: the map
   requirements → coils is one-to-many, and averaging two valid coilsets gives
   an invalid one.
2. **Safety margins** *(implemented)*. Because over-satisfaction is free and
   the max is taken on a finer grid than training uses, train against tightened
   targets (distances +3%, curvature −3%, field error −15%) and randomize the
   quadrature offsets each step.
3. **Where the remaining points are.** Fixed-shape is nearly saturated. The
   open headroom is `variable_shape` (82.5%), where the leader had to shorten
   its optimizer to fit 10,829 runs into four hours. A better first guess
   converts directly into feasibility per second: with ~1.3 s per instance
   available, every optimizer iteration saved by the network is one that can be
   spent on the hard `tight` instances. So the plan is *strong direct model →
   short in-graph refinement*.
4. **In-graph refinement.** Biot–Savart is linear in the currents and smooth in
   the coefficients; the Jacobian is analytic (`x = F c`), so a
   Gauss–Newton/LM step is ordinary tensor algebra that exports to ONNX without
   autograd. `coilstell.train.refine` is the PyTorch prototype for measuring how
   many steps a given warm start needs. Spend the time budget adaptively:
   exit early when all four constraints pass on a fine grid.
5. **More training signal without labels.** With a physics loss, a training
   example needs only a boundary and a target vector, not a coilset.
   ConStellaration has ~158,000 boundaries and only 14,496 are used here; any of
   them **not in the eval split** can be added, with targets resampled from the
   training distribution. Blending pairs of training boundaries is a cheaper
   variant.
6. **Self-distillation.** Refine the model's own predictions offline on GPU
   (cheap with the replica), keep the ones that become feasible, and train on
   them. Repeat. This amortizes the optimizer into the network.
7. **Cheap certain wins.** Return sized circles when they already pass
   (most of `loose`). Evaluate several candidates (ensemble members, retrieved
   neighbours, circles) with the replica inside the graph and return the best.
8. **Architecture.** Predict coils as offsets from the plasma surface (a
   winding-surface parameterization) so the coil–plasma distance is nearly
   built in; share weights across coils with attention so 4–8 coils and four
   `NFP` values help each other.

## 7. Using this repository

```
src/coilstell/physics.py      differentiable replica of the four metrics + the score
src/coilstell/data.py         Hugging Face → compact .npz cache; boundary-level holdout
src/coilstell/model.py        CoilNet: one residual MLP for all 17 shapes
src/coilstell/train.py        score-driven training, holdout evaluation, refine()
src/coilstell/export_onnx.py  export to the benchmark contract + contract check
modal_jobs/coilstell_app.py   Modal: prepare (CPU), train (GPU), export + score (GPU)
tests/test_coilstell.py       analytic checks of the physics and the ONNX contract
```

One-time setup on your machine:

```bash
uv sync
```

```bash
uv run modal setup
```

Build the cache on Modal (3.3 GB of downloads into a Modal volume, CPU only):

```bash
uv run modal run modal_jobs/coilstell_app.py::prepare
```

Train on a GPU (default A10G; set `COILSTELL_GPU=L4`, `A100`, `H100` to change):

```bash
uv run modal run --detach modal_jobs/coilstell_app.py::train --run v1
```

Export, check the contract and score the holdout at official resolution:

```bash
uv run modal run modal_jobs/coilstell_app.py::export --run v1
```

Fetch the file and upload it to a public Hugging Face model repo:

```bash
uv run modal volume get coilstellaration runs/v1/model.onnx model.onnx
```

```bash
uv run huggingface-cli upload YOUR_USER/coilstellaration-direct model.onnx
```

Then submit the repo through the form on the benchmark Space.

**Model selection uses the holdout only** (5% of *training* boundaries, chosen
by a salted hash of the boundary id). The eval split is never downloaded by these
jobs. Keep it that way; it is the one rule of the benchmark.

Run the tests with:

```bash
uv run pytest tests/test_coilstell.py
```
