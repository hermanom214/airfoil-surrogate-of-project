# Airfoil Surrogate Pipeline

## End-to-end tok

```mermaid
flowchart LR
    A[dataset_config.yaml] --> B[build_blockmesh_cases.py]
    B --> C[OpenFOAM simulation cases]
    C --> D[run_cases.py]
    D --> E[CFD + foamToVTK]
    E --> F[data/flow_fields/case_id archive]
    F --> G[extract_flow_fields.py]
    G --> H[case_id.npz]
    H --> I[inspect_flow_npz.py]
    I -->|QA| J[train_ml_model.py]
    F -->|forceCoeffs| J
    F -->|VTK and turbulence| N[extract_pinn_dataset.py]
    H --> N
    I -->|QA| N
    N --> O[558 RANS cases]
    O --> P[Phase A U-Net A/B]
    O --> Q[Phase B coordinate MLP]
    R[unet_pinn fixed split] --> P
    R --> Q
    J --> K[fixed test checkpoint and metrics]
    K --> L[evaluate_ml_model.py]
    K --> M[evaluate_clcd_model.py]
```

Spatial větev používá NPZ z kroku extrakce. `clcd_mlp` používá `postProcessing/forceCoeffs1/0/forceCoeffs.dat` ze stejného case archivu a NPZ nepotřebuje.

## 1. Build cases

[scripts/build_blockmesh_cases.py](../scripts/build_blockmesh_cases.py):

1. vždy regeneruje sampling CSV z `dataset_config.yaml`;
2. smaže existující podadresáře ve spravovaném run rootu;
3. vytvoří jeden case pro každý sampling řádek;
4. smaže existující podadresáře v simulation mirroru;
5. zkopíruje nové cases do OpenFOAM simulačního umístění.

Každý case dostane generovaný `system/blockMeshDict`, upravené `0/U`, upravené `system/forceCoeffs` a `params.json`.

## 2. Run CFD, conversion and archive

[scripts/run_cases.py](../scripts/run_cases.py) hledá validní cases v `openfoam_case_sim_windows/<cases_subdir>`. Zpracuje pouze názvy odpovídající `case_<číselné-id>_...`; pomocí `--start-case-id N` lze spustit pouze ID `N` a vyšší.

Řetězec příkazů je definován v `solver_config.yaml`:

```text
blockMesh
checkMesh
decomposePar -force
simpleFoam -parallel
reconstructPar -latestTime
foamToVTK -latestTime -ascii -fields '(p U)'
```

Runner:

- zapisuje log každého kroku do `logs/`;
- ukončí zjevně divergentní `simpleFoam`, pokud lineární solver dosáhne 1000 iterací a vrátí NaN/Inf nebo reziduum alespoň `1e2`;
- po úspěchu zkopíruje `logs`, `postProcessing`, `system`, `VTK`, poslední numerický time adresář a `params.json` do `flow_fields_output/<case_id>`;
- archiv nepřepisuje – existující cílový adresář způsobí selhání `target_exists`;
- po úspěšné archivaci odstraní pracovní simulation case;
- při dřívějším selhání odstraňuje `processor*`; při selhání VTK/archivace case ponechá pro kontrolu;
- zapisuje `run_status.csv` do kořene simulačních cases.

## 3. Extract regular-grid fields

[scripts/extract_flow_fields.py](../scripts/extract_flow_fields.py) čte archivované cases z `flow_fields_output`. `foamToVTK` již nespouští; očekává VTK vytvořené runnerem.

Pro každý case:

- zjistí poslední numerický time a samostatně vezme lexikograficky poslední `VTK/*.vtk` (při více souborech ověřit shodu);
- načte `p` a `U` přes PyVista z point data, případně z cell data a středů buněk;
- promítne body do xy, použije lineární `scipy.interpolate.griddata` a doplní NaN nejbližším sousedem na mřížce `640 × 320`, `x=[-0.75, 1.75]`, `y=[-0.75, 0.75]`;
- vytvoří `fluid_mask` z otočeného NACA polygonu (1 fluid, 0 solid), hodnoty uvnitř profilu se při výpočtu chyby maskují;
- odmítne fyzikálně neplausibilní pole;
- uloží komprimované `<case_id>/<case_id>.npz`.

Souhrn všech výsledků je `flow_fields_output/flow_dataset_index.csv`. Konstanty mřížky a `MAX_WORKERS=1` jsou aktuálně ve skriptu, nikoli v YAML.

## 4. Inspect and filter

[scripts/inspect_flow_npz.py](../scripts/inspect_flow_npz.py) kontroluje tvar, finite hodnoty, rozsahy polí a rezidua ze solver logu. Vytváří `inspect_plausibility.csv` a diagnostické obrázky. [src/ml_dataset.py](../src/ml_dataset.py) i [src/ml_clcd_dataset.py](../src/ml_clcd_dataset.py) načítají seznam nevyhovujících cases a vynechají je.

| Krok | Cases | Lokální evidence od kořene projektu |
|---|---:|---|
| Sampling a build | 625 | `geometry/generated_profiles/airfoil_sampling_table.csv` a `run/airfoil_surrogate_cases/blockmesh_cases/` |
| Archiv, VTK → NPZ | 609 | `data/flow_fields/flow_dataset_index.csv`, vše `ok` a time 1000 |
| Inspection | 581 OK, 28 nOK | `data/pictures_inspect_flow/inspect_plausibility.csv`, 11 mimo rozsah a 17 manuálně, bez překryvu |
| RANS extrakce | 558 ok, 23 invalid | `data/pinn_dataset/manifest.csv` a `validation_summary.json` |

Chybějících 16 archivů nelze obecně připsat divergenci. [Dílčí status](cfd.md) dokládá 0560. Heuristika při extrakci odmítá téměř konstantní střední polovinu obou os, pokud pro p i velikost rychlosti rozpětí P95−P5 nepřekročí větší z 3 % globálního P99−P1 a absolutní meze (0.5 m²/s², 0.15 m/s).

Inspection navíc kontroluje `Ux ∈ [−20,40] m/s`, `p ∈ [−1000,500] m²/s²` a initial residuals Ux, Uy, p, omega a k. Z alespoň 20 kladných konečných hodnot bere posledních `max(20, ceil(0.1 N))`. Maximum ≥ 0.006 nebo více než dvojnásobný medián druhé poloviny proti první znamená nOK. V uloženém CSV prošlo těmito reziduálními i centrálními kontrolami všech 609 cases. [Manuální QA](suspicious_cases.md) doplňuje vady viditelné v polích. [ml_quality_filter.py](../src/ml_quality_filter.py) vyžaduje CSV, odmítá duplicity a neznámé statusy. Vyřazení nemaže zdrojové soubory.

### Physics-ready větev

[extract_pinn_dataset.py](../scripts/extract_pinn_dataset.py) spojí inspection-OK NPZ s VTK, turbulencí z času 1000 a `nu` z vygenerovaného case. Nepřebírá split Simple U-Netu. [Popis formátu a validace](pinn_dataset.md) vysvětluje zamítnutí 23 cases i omezení masek. [Phase A](phase_a_unet_pinn.md) používá 356/90/112, [Phase B](phase_b_coordinate_mlp.md) vyžaduje stejné existující rozdělení a vzorkuje body až uvnitř cases.

## 5. Train reproducible experiment

[scripts/train_ml_model.py](../scripts/train_ml_model.py) podporuje `simple_unet`, `rans_pinn` a `clcd_mlp`, také samostatný profil `unet_pinn`. Řízené A/B a Phase B používají vlastní skripty.

Společný protokol:

1. vytvořit nebo načíst `fixed_test_split.json`;
2. na development datech provést jeden holdout nebo K-fold CV;
3. volitelně porovnat konfigurace hyperparametrů;
4. vybrat nejlepší konfiguraci bez použití test setu;
5. znovu natrénovat na celé development části;
6. jednou vyhodnotit fixed test set a uložit checkpoint i metadata.

Změna fingerprintu datasetu zastaví běh. Explicitní `--regenerate-split` dovolí vytvořit nový fixed test split.

## 6. Evaluate checkpoint

- [scripts/evaluate_ml_model.py](../scripts/evaluate_ml_model.py): pole `p`, `Ux`, `Uy`, per-case/global metriky a diagnostické grafy;
- [scripts/evaluate_clcd_model.py](../scripts/evaluate_clcd_model.py): Cl/Cd metriky a scatter/residual/error grafy.

U nového checkpointu oba skripty používají uložená `test_case_ids` a checkpoint normalizaci. Legacy checkpointy mají fallback na starý validační split.

## Příkazy

Kroky spouštějte jednotlivě z kořene repozitáře. Build maže spravované adresáře, extrakce a inspection zapisují soubory. Pro existující archiv není třeba spouštět CFD znovu.

```powershell
python -m scripts.build_blockmesh_cases
python -m scripts.run_cases
python -m scripts.extract_flow_fields
python -m scripts.inspect_flow_npz
python -m scripts.extract_pinn_dataset --validate-only --case-id case_0001_naca0008_aoam4p0_u15p0
```

Před trénováním a evaluací zkontrolujte [ochranu cest a splitů](ml_model.md). Historický scalar checkpoint očekává i dnes vyřazené cases. Evaluace může přepsat starší metriky. Pro interpretaci již hotových běhů stačí [uložené výsledky](experimental_results.md).
