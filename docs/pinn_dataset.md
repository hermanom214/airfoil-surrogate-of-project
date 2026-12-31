# Physics-ready RANS dataset

`data/pinn_dataset/` is a separate derived dataset for [Phase A](phase_a_unet_pinn.md) and [Phase B](phase_b_coordinate_mlp.md) experiments. It does not replace or modify the supervised U-Net dataset in `data/flow_fields/`.

Each successful case is stored as `data/pinn_dataset/cases/<case_id>/<case_id>.npz`. Raw physical values are not normalized. Every artifact contains:

- `xy`: `(320, 640, 2)`, metres;
- `fluid_mask`: `(320, 640)`, 1 in fluid and 0 inside the airfoil;
- `airfoil_sdf`: `(320, 640)`, metres, positive in fluid, negative inside the solid, zero on the reconstructed rotated NACA contour;
- `interpolation_valid_mask`: cells successfully sampled from the source CFD mesh and outside the solid;
- `physics_valid_mask`: the preceding masks eroded by two pixels, suitable for centered derivative stencils with radius at most two;
- `p`: kinematic pressure in `m^2/s^2`;
- `U`: `(320, 640, 2)` velocity in `m/s`;
- `k`: turbulent kinetic energy in `m^2/s^2`;
- `omega`: specific dissipation rate in `1/s`;
- `nut`: turbulent kinematic viscosity in `m^2/s`;
- `metadata`: JSON containing case identity, NACA parameters, AoA, `U_inf`, chord, `nu`, Reynolds number, units, source time and validation information.

## Extraction and support

The Cartesian grid and the `p`, `U`, and mask arrays are read from the existing U-Net NPZ artifact, casting fields and coordinates to float32 for grid compatibility without rewriting that dataset. Final-time (`1000`) OpenFOAM binary internal fields `k`, `omega`, and `nut` are attached to the archived VTK mesh and sampled to this grid with PyVista. As in the established U-Net extractor, points outside linear interpolation support receive a finite nearest-neighbour value. `interpolation_valid_mask` preserves the original support information, and those filled cells are excluded from `physics_valid_mask`.

This support describes the **turbulence sampling** only. The original p/U extractor uses projected point-cloud Delaunay interpolation. It stores no simplex-validity mask. [Three-case inspection](unet_pinn_review_fixes.md) identified 29, 23 and 59 evaluated stencils with inputs on triangles intersecting the analytic solid. A valid stencil in the stored mask does not rule this out. The SDF uses Shapely distance to the extraction polygon, with a different trailing-edge coefficient from the mesh generator.

The molecular viscosity is parsed from each corresponding generated case's `constant/transportProperties`; it is not taken from documentation or hardcoded. Reynolds number is `Re = U_inf * chord / nu`.

The geometric SDF is distinct from OpenFOAM turbulence-model wall distance. The archived final-time cases do not contain an OpenFOAM `y`/wall-distance field and do not retain `constant/polyMesh`, so wall distance cannot be regenerated from these archives alone. A solver-derived wall distance requires mesh and patch information. It must not be silently replaced by the geometric SDF in an SST residual.

## Membership and validation

[Extraction](../scripts/extract_pinn_dataset.py) reads `data/flow_fields/` and `run/airfoil_surrogate_cases/blockmesh_cases/` relative to the project root. It checks full archive coverage in `data/pictures_inspect_flow/inspect_plausibility.csv`. Since `f77ebc4` it uses inspection-OK membership independently of any model split.

| Saved stage | Cases | Evidence under `data/pinn_dataset/` |
|---|---:|---|
| Archived / inspection OK / excluded | 609 / 581 / 28 | `validation_summary.json` |
| Requested / saved / invalid | 581 / 558 / 23 | `manifest.csv`, including 67 resumed successes |
| Invalid by affected fields | 14 k, 6 nut, 2 omega, 1 omega and nut | Disjoint message groups in `manifest.csv` |

Rejected rows report non-finite values and sign violations. [Validation](../src/pinn_dataset.py) checks dimensions, finite arrays, k and nut ≥ 0, omega > 0 in fluid, SDF sign and mask inclusion. No clipping is applied. The summary records zero stale artifacts and exact agreement with successful manifest IDs. The 558 cases span Re = 1.0–1.667 million. `data/models/unet_pinn/fixed_test_split.json` separately reserves 112 cases, leaving 446 for development (356 train, 90 validation). The [565-case continuity audit](pinn_continuity_audit.md) predates this population.

## Commands

Run a representative validation without writing files:

```powershell
.venv\Scripts\python.exe -m scripts.extract_pinn_dataset --validate-only `
  --case-id case_0001_naca0008_aoam4p0_u15p0 `
  --case-id case_0625_naca2416_aoa4p0_u25p0
```

For a new extraction use an unused destination. The production readers expect the default `data/pinn_dataset/`, so a separate export does not switch their inputs.

```powershell
.venv\Scripts\python.exe -m scripts.extract_pinn_dataset --output-root data/pinn_dataset_review
```

An existing output requires explicit `--resume`, which validates saved arrays and rewrites the manifest and summary for the requested population. `--clean-rebuild` deletes the default derived dataset and is incompatible with a subset, validation-only or resume. `--workers` defaults to 1. A normal export records `invalid` entries without saving those cases. A processing `error` causes a nonzero exit, as does a failed validation-only check. Inspect both summary and manifest before using a new export. No fixed split is copied.
