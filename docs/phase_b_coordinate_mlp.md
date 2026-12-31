# Phase B: coordinate MLP preflight

Implemented 2026-10-26, Europe/Prague. Branch `main`, inspected HEAD
`9e85a696c8df29d4da196329f58b18e129c032ac`. No applicable AGENTS.md was found
in the repository, relevant subdirectories, or ancestor directories.

This is a new model family registered as `mlp_pinn`. U-Net architectures,
losses and RANS implementations are unchanged. The initial choices below are
experimental starting values, not optimized hyperparameters.

## Architecture and physical contract

The independent-point network is `7 -> 128 -> 128 -> 128 -> 128 -> 128 -> 3`,
with Tanh after every hidden layer: **67,459 parameters**. Tanh permits smooth
first and second derivatives. No dropout, batch normalization, Fourier features,
mixed precision, image gradient matching, or explicit boundary loss is used.
Initialization follows PyTorch Linear defaults under deterministic seed 42.

Features, in order:

| Feature | Definition |
|---|---|
| x, y | Physical metres divided by each case's chord |
| m | `camber_percent / 100 / 0.1` |
| p | `camber_position_tenths / 10 / 0.5` |
| t | `thickness_percent / 100 / 0.2` |
| AoA | Degrees converted to radians |
| speed | `U_inf / 20 m/s` |

For symmetric airfoils m=p=0. Numeric geometry comes from structured metadata;
the NACA identifier is never an input feature. Fixed analytic scaling needs no
statistics from validation/test. Coordinates remain in the global flow frame;
AoA controls geometry rotation, while inflow remains `(U_inf,0)`.

`forward(xy, conditions)` accepts arbitrary `[N,2]` physical coordinates and
`[N,8]` conditions `[m,p,t,AoA_deg,U_inf,chord,p_inf,nu]`. The final three
conditions control reconstruction/physics rather than becoming redundant
network features. `predict_batched` supplies bounded pointwise inference.

Outputs are `[p*, ux*, uy*]`, with

```
p*  = (p - p_inf)/(0.5 U_inf^2)    p  = p_inf + 0.5 U_inf^2 p*
ux* = (Ux - U_inf)/U_inf           Ux = U_inf (1 + ux*)
uy* = Uy/U_inf                    Uy = U_inf uy*
```

Pressure is OpenFOAM modified **kinematic** pressure in m²/s², not Pa.
`p_inf=0` is explicitly configured from the actual outlet pressure condition;
the NPZ metadata does not provide an independent pressure-reference field.
These transformations match the existing improved U-Net convention.

## Dataset and masks

Actual persisted membership is **558 cases: 356 train, 90 validation, 112 fixed
test**. The runner requires the existing `data/models/unet_pinn/fixed_test_split.json`
and reuses the established seed-42 holdout construction for development cases.
It refuses missing splits, incompatible population or overlapping partitions.
It never creates a split. All points inherit their case's partition.

The actual NPZ schema is `xy [320,640,2]`, `U [320,640,2]`, scalar grids
`p,k,omega,nut,fluid_mask,airfoil_sdf,interpolation_valid_mask,physics_valid_mask`
all `[320,640]`, plus scalar JSON `metadata`. Geometry, AoA, speed, chord, nu,
units and source time are read from that JSON. The model does not require these
grid dimensions. The inspected grid spans x=[-0.75,1.75], y=[-0.75,0.75] m.

All metadata were inspected: chord=1 m, nu=1.5e-5 m²/s;
camber=0/1/2 percent; camber-position=0/2/4 tenths;
thickness=8/10/12/14/16 percent; AoA=-4/-2/0/2/4 degrees;
U_inf=15/17.5/20/22.5/25 m/s. `k` and `omega` are not model targets or inputs.

Supervised support is fluid AND interpolation-valid AND finite xy/p/U.
Physics support additionally requires the persisted physics-valid mask,
finite nonnegative nut and a valid 3x3 nut-gradient stencil. Outermost grid
points are excluded. No solid or nearest-neighbour-filled interpolation point
is eligible. Invalid CFD values are excluded, never clipped.

Each stream samples uniformly without replacement. Counts exceeding support
raise an error. The seed is SHA256-derived from sampling seed, optimizer step,
structured case ID and stream name. This isolates supervised and collocation
sequences from model initialization and physics execution. Both arms generate
both streams even when A skips physics. Per-step case IDs and cumulative point
ID hashes are saved; the immutable grid, seed and algorithm reconstruct IDs
and coordinates. Validation uses step=0 every time, giving a fixed point set.
There is no adaptive collocation or regional oversampling. Every eligible point
has inclusion probability n/N in its stream.

## Autograd RANS and objectives

Differentiation is with respect to leaf **physical xy**, through the network's
`xy/chord` operation, with `create_graph=True`. It therefore includes 1/chord
and 1/chord² factors automatically. Reconstruction happens before derivatives.

```
Rc = ux + vy
Axx = 2(ux - Rc/3); Ayy = 2(vy - Rc/3); Axy = uy + vx
tau = (nu + nut) A
div(tau)x = (nu+nut)(dAxx/dx+dAxy/dy) + nut_x Axx + nut_y Axy
div(tau)y = (nu+nut)(dAxy/dx+dAyy/dy) + nut_x Axy + nut_y Ayy
Rmx = u ux + v uy + u Rc + px - div(tau)x
Rmy = u vx + v vy + v Rc + py - div(tau)y
Rc* = Rc chord/U_inf
Rm* = Rm chord/U_inf²
```

This is the reviewed conservative continuum operator with the 3D deviatoric
trace convention for embedded 2D flow. No explicit -2k/3 contribution is added.
nu is constant within each case. Reference nut values and physical nut
gradients are supplied explicitly at stored collocation points. The gradient
uses second-order centered differences in physical coordinates, computed
in float64 and cast to float32. Autograd differentiates the strain; the product
terms above incorporate variable nut. Differentiable nut inputs are rejected
to prevent double counting. No arbitrary-point nut interpolation is claimed.

Let q be the normalized target, w=1+3 wall+3 wake, and P the supervised sample:

```
Ldata = sum_{i in P} w_i [sum_{j=1}^3 (qhat_ij-q_ij)^2 / 3] / sum_i w_i
Lc = mean((Rc*)²)
Lm = mean((Rmx*)² + (Rmy*)²)
A: L = Ldata
B: L = Ldata + 0.1 Lc + 0.1 Lm
```

The stored-point wall and wake masks reuse existing helpers: raster wall
distance <=0.05 chord, and body-frame 0.9<=x/c<=1.75, |y|/c<=0.20, undoing the
project's -AoA rotation about quarter chord. Weights are 1/4/4/7. These raster
weights are used only at stored points; arbitrary inference needs no mask.
The weighted finite-sample ratio estimates a weighted objective and has finite
sample ratio bias. There is no image-space gradient penalty.

Logs separate data loss, unweighted normalized continuity/momentum-x/momentum-y
MSE, dimensional residual MSE, each RMS, weighted physics contributions, total,
finite gradients, gradient norm, counts and synchronized timing. Uncomputed
training physics in A is absent, with `physics_computed=false`, not reported as
zero residual. Validation computes physics for both arms.

## Resolved A/B settings and training budget

Both profiles share the `phase_b` section of `configs/ml_models_config.yaml`.
The dedicated loader avoids changing the existing image-training dataclasses.

| Setting | Both arms |
|---|---|
| Model | Five hidden Tanh layers, width 128, float32 |
| Optimizer | Adam, lr=0.001, weight_decay=0, no scheduler |
| Initialization/sampling seeds | 42 / 42 |
| Cases per update | 2 |
| Supervised/collocation points per case | 1024 / 256 |
| Validation points per case | 512 supervised, 128 physics |
| Validation frequency | Every 178 steps, plus final requested step |
| Checkpoint selection | Lowest supervised validation loss |
| Boundary/gradient penalties | Disabled / absent |
| Maximum explicit step budget | 10,000; never launched automatically |
| A weights (continuity,momentum) | (0,0) |
| B weights (continuity,momentum) | (0.1,0.1), unoptimized starting values |

One epoch means one shuffled traversal of the 356 training cases: 178 updates,
364,544 supervised and 91,136 collocation samples. Samples refresh between
epochs. With other case batch sizes, steps_per_epoch must be updated to the
ceiling of training-count/batch-size. `--steps` is required. A smoke run permits
at most 3 steps; a pilot permits at most 20. Production and pilot checkpoint
destinations are distinct, and every run rejects existing output directories.

The proposed next diagnostic is 10 steps per arm: 20,480 supervised and 5,120
collocation samples per arm, final validation on all 90 validation cases. This
is a mechanics pilot, not enough to assess surrogate quality or optimize the
weights. It has not been run. The 10,000-step cap is a future starting ceiling,
not an instruction to run full training or evidence of convergence.

## Numerical verification and CUDA smoke evidence

Independent float64 polynomial tests cover all six first derivatives, non-unit
chords 0.4/2.7, U_inf=7/23, pressure offset 17, divergence-free and divergent
fields, conservative U div(U), constant/variable viscosity, 3D deviatoric stress,
target channel order, pressure gauge invariance, and finite nonzero parameter
gradients from physics alone. Constant fields and arbitrary point counts are
also tested. Dataset tests check masks, deterministic paired streams and epoch
coverage. Evaluator tests check physical fields, curves, identical-model
residuals, fixed validation and comparison rejection of different sampling.

Recorded first-derivative maximum absolute error: **0** for every channel in
the four tested chord/speed combinations. For polynomial u=x²+y², v=xy,
p=3x+4y+11, nu=0.07 and nut=0.4+bx+cy, the independent analytical references are

```
Rc = 3x
Rmx = 5x³ + 7xy² + 3 - [5(0.47+bx+cy) + 2bx + 3cy]
Rmy = 5x²y + y³ + 4 - 3by
```

Constant-viscosity errors: Rc=0, Rmx=4.44e-16, Rmy=8.88e-16.
Variable-viscosity errors (b=0.3,c=-0.2): Rc=0, Rmx=4.44e-16, Rmy=1.33e-15.
The separate centered-nut-gradient polynomial test passes absolute tolerance
1e-7 after float32 conversion. These are independent analytical checks, not
agreement between two implementations of the same operator.

The real-data smoke ran exactly **two optimizer steps**, using actual training
cases `case_0386_naca2208_aoa0p0_u15p0` and
`case_0464_naca2214_aoa0p0_u22p5`. Each step used 2048 valid supervised and
512 valid collocation points, full reconstruction, continuity, momentum and
backward. All 12 parameter tensors had finite gradients; no checkpoint was saved.

| Measurement | Step 1 | Step 2 |
|---|---:|---:|
| Data loss | 0.0094589991 | 0.0069849459 |
| Continuity MSE, normalized | 0.0001774672 | 0.0006797910 |
| Momentum-x MSE, normalized | 0.0005229530 | 0.0019901157 |
| Momentum-y MSE, normalized | 0.0000919757 | 0.0000545300 |
| Total objective | 0.0095382379 | 0.0072573894 |
| Gradient norm | 0.1157094 | 0.0440146 |
| Forward seconds | 6.229310 | 0.002898 |
| Physics seconds | 2.828606 | 0.034868 |
| Backward/check seconds | 0.416823 | 0.033699 |

GPU: GTX 1070 Ti, 8191.875 MiB; PyTorch 2.7.1+cu118, CUDA 11.8. Peak allocated
**116.186 MiB**, reserved **138 MiB**. Timed two-step loop: **10.828455 s**,
including first-use CUDA overhead; metadata loading and before/after dataset
hashing are excluded. CUDA timing is synchronized. No OOM or precision fallback
occurred. The chosen counts fit comfortably, but this smoke is not a production
throughput benchmark or evidence of accuracy. Residuals may rise while the
data objective falls; no quality conclusion is drawn from two updates.

Artifacts: `outputs/diagnostics/mlp_pinn_preflight/{resolved_config.json,
experiment_metadata.json,training_history.json}`;
`outputs/diagnostics/mlp_pinn_safety/{before.json,after.json,numerical_tests.xml,
numerical_errors.json}`. Diagnostics are ignored by git. No production model
was saved and no existing artifact was overwritten.

## Reproducibility

SHA256 values from the successful smoke:

```
dataset:   fc8158dacfc439833d8e07199fbabffed86c58eeb79817373088095c69ba82ed
train:     2bd0cd82944c7f945a2c730ab9104cacc072f47692da0848ddfb85f6b362aa20
validation:f72bdf51349061fb851b908f849f52c4d5405a63e2b28e8297dffd64be848199
fixed test:33d710600637b4da9e51eeed74c6e59b4d21377777846c5f1ca55b051ffe3408
initial:   6c7ce914a8c9853d21557381a120a4c95537272831ad54eb06307802965b0fbe
samples:   a0c2ea451f306875d6672f0c3178970034e3851166a2c8b0c8d6d3cec1755e3a
```

Dataset hashing covers relative case-artifact paths and complete bytes, using
the established helper. The before/after full dataset hashes match. Membership
hashes use sorted case IDs. Metadata records full partitions, configuration,
initial state, operator version, environment and sample sequence. A/B use a
single shared configuration and deterministic initialization. The comparator
rejects different seeds, budgets, architecture, normalization, membership,
dataset bytes, initialization or sampling hashes. It never tunes parameters.

## Boundary inspection and scientific limits

The actual stored `case_0001.../0/U`, `0/p`, and `params.json` identify
`templates/openfoam_base_case_yPlus1` as the source. Both actual files and that
template give: inlet fixed U=(U_inf,0,0), p zeroGradient; outlet U zeroGradient,
p fixedValue=0; top/bottom/farfield U slip, p zeroGradient; airfoil U noSlip,
p zeroGradient; frontAndBack empty. No condition is invented from the cropped
ML grid's edges. Those edges are not the external CFD boundaries.

The NPZ supplies interior Cartesian points, not exact patch coordinates or
wall-face samples. Source blockMesh geometry and the rotated analytic NACA
contour could support future patch-specific coordinates after validation.
Future isolated BC terms could enforce actual inlet U, wall no-slip, outlet
p=0, pressure normal derivatives, and slip normal velocity/appropriate
tangential derivative. They need correct patch normals and exact locations;
they are deliberately absent from this baseline.

Important limits:

- Physics uses reference nut and its approximate grid gradients. Arbitrary
  coordinate p/U inference works, but off-grid physics requires a validated
  differentiable nut representation or externally supplied physical gradients.
  This is not a standalone turbulence closure or full SST PINN.
- The conservative continuum residual is not OpenFOAM's discrete finite-volume
  residual. CFD interpolation and grid differences have their own residual
  floor; comparison with CFD reference residuals is a diagnostic, not equality.
- Validity masks remove unsupported wall-adjacent interpolation. Near-surface
  Cp is a binned proxy within 0.03 chord of the analytic wall, split by the
  NACA mean camber line. It is not true wall Cp, and bin counts must be inspected.
- Uniform point sampling favors large regions by area; regional weights alter
  the objective but do not guarantee narrow wake/surface resolution. Wake
  profiles are binned stored-point Ux deficits at body x/c=1.1,1.4,1.7.
- No explicit boundary loss or hard boundary satisfaction is provided.
- One seed cannot establish robustness. Generalization outside observed
  geometry/AoA/speed ranges remains untested. All observed chords and nu are
  fixed; generalization across Reynolds numbers arising from changed chord/nu
  requires an additional Reynolds condition or a new input design.
- Lower residuals do not imply better pressure, Uy, Cp, or wake reconstruction.
  No fixed-test results were used for design, selection or hyperparameter tuning.

## Commands for the next bounded pilot and comparison

From repository root in PowerShell; these commands were **not run**:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_mlp_pinn --profile mlp_pinn_supervised --pilot --steps 10 --device cuda
.\.venv\Scripts\python.exe -m scripts.train_mlp_pinn --profile mlp_pinn_physics --pilot --steps 10 --device cuda
.\.venv\Scripts\python.exe -m scripts.compare_mlp_pinn --supervised data/models/mlp_pinn_supervised/pilot/coordinate_mlp.pt --physics data/models/mlp_pinn_physics/pilot/coordinate_mlp.pt --partition validation --case-count 8 --point-batch 512 --physics-points 2048 --device cuda --output outputs/experiments/mlp_pinn_pilot_validation
```

Pilots save to new `data/models/mlp_pinn_{supervised,physics}/pilot/` directories.
Only the selected supervised-validation checkpoint is saved. Validation uses
all 90 cases even in a pilot. To evaluate the locked pair on the full fixed
test partition later, after freezing all choices:

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_mlp_pinn --supervised data/models/mlp_pinn_supervised/pilot/coordinate_mlp.pt --physics data/models/mlp_pinn_physics/pilot/coordinate_mlp.pt --partition test --point-batch 512 --physics-points 2048 --device cuda --output outputs/experiments/mlp_pinn_pilot_fixed_test
```

Omit case-count (or use 0) for all cases; physics-points=0 evaluates every
eligible collocation point in bounded chunks. All valid supervised grid points
are evaluated for full-domain, near-airfoil, wake and outer-flow MAE/RMSE.
Per-case JSON stores Cp/deficit curves, counts, selected physics point IDs,
model and CFD reference continuity/momentum RMS. CSV and pooled summaries
compare physical field errors. Model residuals use autograd; reference
residuals reuse the existing grid continuum diagnostic on the same point IDs.
Evaluation refuses reused destinations and incompatible checkpoint pairs.

## Files, checks and repository safety

New source: `src/mlp_pinn.py`, `src/mlp_pinn_data.py`,
`src/mlp_pinn_evaluation.py`, `scripts/train_mlp_pinn.py`,
`scripts/compare_mlp_pinn.py`, `tests/test_mlp_pinn.py`, this document.

Modified: `src/ml_models.py` implements the reserved factory entry;
`configs/ml_models_config.yaml` adds a separate Phase B section;
`tests/test_unet_pinn.py` updates its obsolete reserved-entry expectation;
`.gitignore` adds only the new test's allowlist rule. All pre-existing user
edits to ignore/configuration/requirements remain intact; requirements was
not edited by this task.

The final full repository suite passed **175 tests**. This includes an
additional independent check of the actual network's first and second
derivatives against a hand-configured analytical Tanh field, with unequal x/y
coefficients and non-unit chord. Focused tests,
compileall for the new modules/scripts, and `git diff --check` passed.
Numerical results are persisted in the XML/JSON above.

SHA256 verification of **2,084 pre-existing model and output files** found no
changes. Full dataset bytes also match before and after smoke. No CFD was
regenerated, no dataset or split was modified, no inspection result or U-Net
checkpoint changed, no prior experiment was deleted, no commit was created,
and no full training or pilot was launched. Two smoke optimizer steps were
the only training performed.

Final `git status --short` (the requirements change and most ignore/config
changes predate this task):

```
 M .gitignore
 M configs/ml_models_config.yaml
 M requirements.txt
 M src/ml_models.py
 M tests/test_unet_pinn.py
?? docs/phase_b_coordinate_mlp.md
?? scripts/compare_mlp_pinn.py
?? scripts/train_mlp_pinn.py
?? src/mlp_pinn.py
?? src/mlp_pinn_data.py
?? src/mlp_pinn_evaluation.py
?? tests/test_mlp_pinn.py
```

`git diff --check`: exit 0, no whitespace errors. Git reports existing Windows
line-ending notices and an inaccessible `.pytest_cache` during status; tests
were run with the pytest cache provider disabled.
