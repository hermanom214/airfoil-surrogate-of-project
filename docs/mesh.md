# Mesh Workflow (blockMesh-only)

## Generování

Aktivní síť je procedurální C-grid kolem NACA 4-digit profilu. Nepoužívá STL ani `snappyHexMesh`.

Pro každý řádek sampling table:

1. [src/case_builder.py](../src/case_builder.py) zkopíruje `templates/openfoam_base_case_yPlus1`;
2. [src/blockmesh_generator.py](../src/blockmesh_generator.py) vytvoří horní a dolní křivku profilu s LE clusteringem;
3. profil se natočí o `−AoA` kolem čtvrtiny tětivy;
4. z konfigurace vzniknou body, bloky, spline edges a boundaries C-gridu;
5. zapíše se `system/blockMeshDict`, `0/U`, `system/forceCoeffs` a `params.json`.

Vstupní rychlost mění `0/U` a referenční `magUInf` ve `forceCoeffs`, nikoli topologii sítě.

## Aktuální sampling

Hodnoty z [configs/dataset_config.yaml](../configs/dataset_config.yaml):

- camber: `0, 1, 2` %;
- pozice camberu: `2, 4` desetiny tětivy; pro nulový camber se tvoří symetrický `00xx` profil;
- tloušťka: `8, 10, 12, 14, 16` %;
- AoA: `-4, -2, 0, 2, 4` stupňů;
- inlet velocity: `15, 17.5, 20, 22.5, 25 m/s`.

[Generátor](../src/generate_sampling_table.py) prochází camber, jeho pozici a tloušťku. Po odstranění duplicit symetrických profilů vzniká `5 + 2 × 2 × 5 = 25` geometrií. Pro každou následuje AoA a jako nejrychleji se měnící parametr rychlost, celkem `25 × 5 × 5 = 625` řádků. Číslování začíná jedničkou, např. `case_0001_naca0008_aoam4p0_u15p0` znamená −4° a 15 m/s. Pořadí je součástí identity case. Build vždy regeneruje `geometry/generated_profiles/airfoil_sampling_table.csv`.

## Geometrie a vývoj C-gridu

Pro NACA 2412 je maximální prohnutí `m=0.02` v `p=0.4` tětivy a relativní tloušťka `t=0.12`. Pro `s=x/c` sestaví `camber_line_and_slope` dvě navazující paraboly. Před maximem je `yc/c=m(2ps−s²)/p²`, za ním `m(1−2p+2ps−s²)/(1−p)²`. U symetrického profilu je střednice nulová. Horní a dolní strana vzniknou posunem o poloviční tloušťku kolmo ke střednici. Tětiva v datasetu je 1 m.

- **LE** — po první verzi `5ca4fa8` upravily `2f42786` a `b6a9546` náběžnou hranu. `le_clustered_spacing` umocní kosinové rozložení a vyhladí začátek, aby se omezil skok v rozteči. Přední blok mezi horní a dolní částí zůstává i při vypnutém geometrickém zaoblení `enable_le_cap`. Jeho rozsah určuje poloha kolem `0.028 c`, nezávisle na hustotě parametrických bodů.
- **TE** — úprava `5fe2edc` a následný vývoj oddělily zadní část profilu a napojení wake. Generátor používá uzavřenou tloušťkovou křivku (koeficient `−0.1036` u `s⁴`). Polygon pro ML masku v [flow_extractor.py](../src/flow_extractor.py) používá `−0.1015`. U TE nelze předpokládat totožné kontury. Pro přechod se hledá společný index obou stran podle x po rotaci. YAML hodnota `0.995` se v kódu omezí na cílových `0.98`. Za TE je krátký řez ve směru globálního x.
- **Stěna a wake** — série `42c12a2` až `352e9a4` směřovala k nízkému y+, `85b81f4` rozšířil síť. `simpleGrading` určuje poměr velikostí krajních buněk ve směru lokální osy bloku. Silné roztažení od profilu a jemná příčná rozteč v úplavu se kombinují s postupným zhrubnutím po proudu od x=12 do 20 m. Hodnota y+ ≈ 1 je návrhový cíl, bez uložené distribuce y+ nelze potvrdit jeho splnění všude.

## Aktuální parametry sítě

| Skupina | Hodnoty |
|---|---|
| Doména | `x_min=-5`, `x_max=12`, `x_far=20`, `y_min=-5`, `y_max=5`, `z_half=0.05` |
| Rozlišení | `n_airfoil_half=520`, `n_streamwise_near=240`, `n_wall_normal=170`, `n_wake_x=320`, `n_far_wake_x=80`, `n_z=1` |
| Grading | `grading_to_wall=2400`, `grading_le_tangent=0.65`, `grading_wake_x=1.35`, `grading_far_wake_x=4.0` |
| LE | `le_cluster_exp=2.8`, `enable_le_cap=false`, `le_topology_fraction=0.028`, `n_le_cap_normal=42` |
| TE/wake | `te_transition_fraction=0.995`, `wake_cut_length=0.0001` |

`n_airfoil_half` je počet bodů křivky na stranu. Počet buněk devíti hex bloků vychází `240 × (4 × 170 + 42 + 2 × 320 + 2 × 80) × 1 = 365 280`. `frontAndBack` používá `empty`, takže jedna buňka přes tloušťku představuje 2D úlohu.

## Build a validace

```powershell
python -m scripts.build_blockmesh_cases
python -m scripts.run_cases
```

Build skript před vytvořením nové sady odstraní všechny podadresáře v obou spravovaných `blockmesh_cases` kořenech. Runner následně pro každý case spustí `blockMesh` a `checkMesh` před solverem. Při nenulovém návratovém kódu se další kroky nespustí. Textové hlášení `Failed 1 mesh checks.` však může projít. Všech 609 lokálních `data/flow_fields/<case_id>/logs/02_checkMesh.log` uvádí 365 280 buněk, vysoký aspect ratio a jednu neúspěšnou kontrolu. U `case_0001_naca0008_aoam4p0_u15p0` je maximum 2762.473 (1898 takových buněk), max. neortogonalita 83.50° a max. skewness 3.013. Dopad na přesnost sil a TE nebyl izolován studií nezávislosti na síti. Viz [CFD audit](cfd.md).

Každá změna parametrů sítě by měla být nejdříve ověřena na malé reprezentativní sadě profilů, AoA a rychlostí; skript zatím nemá subset/smoke přepínač pro build ani CFD.
