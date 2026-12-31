# CFD Workflow (OpenFOAM)

## Solver chain

Aktuální řetězec jednoho case je:

1. `blockMesh`
2. `checkMesh`
3. `decomposePar -force`
4. `simpleFoam -parallel`
5. `reconstructPar -latestTime`
6. `foamToVTK -latestTime -ascii -fields '(p U)'`
7. archivace vybraných výsledků
8. odstranění úspěšného pracovního case

Prvních pět kroků a `foamToVTK` jsou v [configs/solver_config.yaml](../configs/solver_config.yaml). Implementace, divergence guard, archivace a cleanup jsou v [src/case_runner.py](../src/case_runner.py).

## Spuštění

```powershell
python -m scripts.run_cases
python -m scripts.run_cases --start-case-id 30
```

`ThreadPoolExecutor` používá `run_cases.max_workers=1`. Uvnitř case běží `simpleFoam` přes `mpiexec -np 6` podle `case_runner.n_procs`. Šablona má `numberOfSubdomains 6` a metodu `scotch`. Při změně počtu MPI procesů musí rozklad odpovídat. Adresáře bez `0`, `constant` a `system` ignoruje; filtr `--start-case-id` funguje jen pro názvy `case_<id>_...`.

## Fyzikální a numerické nastavení šablony

Šablona [openfoam_base_case_yPlus1](../templates/openfoam_base_case_yPlus1) používá:

- steady incompressible RANS solver `simpleFoam`;
- model `kOmegaSST`;
- kinematickou viskozitu `1.5e-5 m²/s`;
- low-Re wall treatment se sítí cílenou přibližně na `y+ ≈ 1`;
- `empty` front/back boundary pro 2D výpočet.

Proudění je v globální ose x. Geometrii otáčí builder, inlet má `U=(U_inf,0,0)` a `p zeroGradient`. Na outletu je `U zeroGradient` a `p fixedValue 0`. Top, bottom a farfield mají `U slip`, airfoil `noSlip` a na těchto hranicích má p nulovou normálovou derivaci. Okraje výřezu ML leží uvnitř CFD domény.

| Veličina | Inlet / počáteční pole | Airfoil |
|---|---|---|
| k [m²/s²] | 0.002 | `fixedValue` 1e−10 |
| omega [1/s] | 300 | `omegaWallFunction` |
| nut [m²/s] | `calculated` / 0 | `nutLowReWallFunction` |

`p` je modifikovaný kinematický tlak [m²/s²]. Pro `Cp=(p−p_inf)/(0.5 U_inf²)` se používá `p_inf=0`. [Editor](../src/file_editors.py) nastaví `magUInf`, `lRef=c` a `Aref=c × 2 z_half=0.1 m²`. Oprava `612284a` zohledňuje skutečnou šířku extruze. Všech 609 archivovaných `system/forceCoeffs` obsahuje `Aref 0.1`. `rhoInf=1.225 kg/m³`, drag směřuje do +x, lift do +y. Koeficienty jsou bezrozměrné a zapisují se každou iteraci do `postProcessing/forceCoeffs1/0/forceCoeffs.dat`.

`controlDict` provádí nejvýše 1000 SIMPLE iterací (`endTime=1000`) a zapisuje koncový stav (`writeInterval=1000`, `purgeWrite=1`, binary + compression). Residual control může solver ukončit dříve.

Hlavní schémata jsou `steadyState`, `Gauss linear`, bounded `linearUpwind` pro `U`, limited linear pro turbulence scalars a corrected laplacian/snGrad. [fvSchemes](../templates/openfoam_base_case_yPlus1/system/fvSchemes) používá pro wall distance `meshWave`. [fvSolution](../templates/openfoam_base_case_yPlus1/system/fvSolution) nastavuje GAMG pro p (relTol 0.08), smoothSolver pro U, k a omega (relTol 0.05), toleranci 1e−6, `consistent yes` a dvě neortogonální korekce. Relaxace p/U/k/omega je 0.3/0.5/0.3/0.2. `residualControl` míří na 1e−5 u všech čtyř polí. Dosažení času 1000 samo konvergenci nedokládá.

## Detekce divergence

Během `simpleFoam` runner sleduje log. Proces ukončí, pokud řádek lineárního solveru současně hlásí 1000 iterací a:

- final residual je NaN nebo Inf; nebo
- absolutní final residual je alespoň `1e2`.

Takový case dostane stav `nOK(...)` a zbývající kroky se přeskočí.

## Logy, archiv a cleanup

Per-case logy:

```text
logs/01_blockMesh.log
logs/02_checkMesh.log
logs/03_decomposePar.log
logs/04_simpleFoam.log
logs/05_reconstructPar.log
logs/06_foamToVTK.log
```

Po úspěchu se do `flow_fields_output/<case_id>` kopírují `logs`, `postProcessing`, `system`, `VTK`, nejnovější numerický time adresář a případný `params.json`.

Archivace záměrně nepřepisuje existující case adresář. Pokud cíl existuje, status je `target_exists(...)` a pracovní case zůstane. Po úspěšné archivaci se pracovní simulation case odstraní. Při selhání během solver chain se odstraní `processor*`; při selhání `foamToVTK` nebo archivace se case ponechá pro diagnostiku.

`run_status.csv` obsahuje stavy blockMesh, checkMesh, simpleFoam, foamToVTK, archivace, cleanup, celkový status a runtime.

CSV se zapisuje pro právě zpracovanou dávku. Lokální `openfoam_case_sim_windows/blockmesh_cases/run_status.csv` pokrývá ID 0501–0625, 124× ok a 1× `nOK(simpleFoam_diverged_nan)` u 0560. Stav `checkmesh_status=ok` znamená úspěch procesu. [Kontrola textu logů](mesh.md) odhalila varování napříč archivem.

## Kontrola fyzikální plausibility

[scripts/audit/audit_cfd_flow_fields.py](../scripts/audit/audit_cfd_flow_fields.py) a [audit_cfd_followup.py](../scripts/audit/audit_cfd_followup.py) doplňují plošnou [kontrolu datasetu](pipeline.md) cílenými sondami. Zdrojem je `outputs/cfd_field_audit/`, zejména `selected_cases.csv` (8 záměrně vybraných cases včetně vyřazeného 0073), `quantitative_probes.csv` a `cfd_field_audit.md`. Jde o CFD diagnostiku bez ML splitu.

| Kontrola | Výsledek a interpretace |
|---|---|
| Symetrie NACA 0012 při ±4°, 20 m/s | `pm4_convergence_statistics.csv` ukazuje rozdíl velikostí Cl 8.5 % a Cd 11.2 % v posledním vzorku, po průměru 200 vzorků 5.2 % a 1.3 %. Pozdní výkyv u +4° připouští neúplnou konvergenci. |
| Extrém rychlosti u 0073 | `native_velocity_extremum.json` uvádí 1.869 U_inf v rastru a 1.882 U_inf v nejbližším VTK bodu. Extrém existoval už v CFD. |
| Tlak u TE | `trailing_edge_cp_diagnostics.csv` ukazuje hladké zotavení Cp u 0012 a 2412 při 0°. Lokální maximum u 0012 při +4° poblíž x/c=0.987 je i v nativním patchi. Příčina není prokázána. |
| Rozlišení wake | `native_wake_resolution.csv` pro pět hlavních cases dává příčné mediány 0.000277–0.000299 c oproti 0.004702 c v rastru. Podélně je naopak nativní krok asi 0.030 c. To motivovalo [samostatný experiment](highres_local_wake.md). |

Větev `validation_agent` (`8f70ef5`) přidává `src/cfd_validation_agent` pro logy, mesh, rezidua a síly. Lokální `outputs/cfd_validation_agent_before/summary.csv` obsahuje 5× REVIEW, `outputs/cfd_validation_agent_refined/summary.csv` 5× PASS. Jde o malé výstupy různých verzí pravidel mimo `main`. Výběr dat pro ML nadále určuje `inspect_plausibility.csv`.
