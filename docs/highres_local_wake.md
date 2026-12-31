# High-resolution local wake

## Stav větve

Experiment je na `experiment/highres-local-wake` (`71fb054`). Po přidání v `a859807` jej `b3d4cd3` oddělil od `main`. Na experimentální větvi následovaly změny evaluace `360b2bc` a testy souřadnic masek `71fb054`. Níže uvedené čtyři skripty nejsou na aktuálním `main`. Zdroj lze prohlédnout bez změny větve.

```powershell
git show experiment/highres-local-wake:scripts/evaluate_local_wake_unet.py
git diff --stat a859807^ experiment/highres-local-wake
```

Prototypový report leží v `outputs/highres_wake_patch_feasibility/` u hlavního checkoutu. Cesty `data/` níže jsou relativní ke kořeni vedlejšího worktree `../airfoil-surrogate-of-project-highres-local-wake/`. Lokálně jsou tam patche a lokální model. Větev pro export a porovnání navíc očekává v rámci svého kořene globální archiv, split a improved checkpoint. Samotné přepnutí větve tyto ignorované soubory nezajistí.

## Proč lokální raster

[CFD audit](cfd.md) ukázal ztrátu příčného rozlišení v úzkém úplavu. `scripts/highres_wake_patch_feasibility.py` ověřil, co lze zachovat bez nového CFD. Pro 12 akceptovaných cases a 5 stanic na case (bez 0073, bez výběru ML checkpointu) klesl medián RMSE profilů `Ux/U_inf` proti nativně odvozenému profilu z 0.004172 na 0.000123. Přes šířku polovičního deficitu připadlo v mediánu 3.9 vzorku globálně a 19.7 lokálně. Zlepšilo se 60/60 profilů. Zdroj `report.md`, `selected_cases.csv` a `highres_patch_metrics.csv` v prototypové složce. Verdikt `PROCEED_TO_LOCAL_UNET_EXPERIMENT` se týká věrnosti exportu.

## Export a model

`scripts/export_local_wake_dataset.py` vzorkuje archivované VTK v souřadnicích profilu, při dotazu do CFD rotuje o −AoA kolem 0.25 c. Ux a Uy zůstávají globální. Lineární Delaunay interpolaci doplňuje nearest mimo podporu a geometrická maska. `data/flow_fields_highres_wake/dataset_summary.json` eviduje 581 NPZ, 946 452 372 B, čas exportu 3632 s. Rozsah x/c 0.70–1.75, y/c −0.15 až 0.15, `ny × nx = 480 × 272`, dx/c 0.003875, dy/c 0.000626.

`scripts/train_local_wake_unet.py` trénuje samostatný SimpleUNet 5→3 s encoderem 32/64/128 a bottleneckem 256. Používá perturbace, gradient loss 0.1 a nulové přídavné váhy wall a wake. Wake zabírá v průměru 80.38 % všech pixelů na 465 development cases. Maska již používá body frame, proto se při jejím sestavení neotáčí podruhé. Tuto konvenci ověřuje `tests/test_local_wake_dataset.py`.

V `data/models/simple_unet_local_wake_v1/` jsou `local_region_fraction_summary.json`, `split_metadata.json`, `cv_results.json`, `simple_unet_airfoil.pt`, `final_test_metrics.json` a `runtime.json`. Stejný split jako globální Simple U-Net, 5-fold CV 372/93, finální fit 465, fixed test 116. Adam, batch 2, lr 0.001, 30 epoch. Celkem 3926 s, finální fit 783 s. Test objective 0.34096 zahrnuje gradienty na lokální rozteči. Nelze jej porovnávat s objective globální sítě.

## Vyhodnocení na společném patchi

`scripts/evaluate_local_wake_unet.py` převzorkuje globální `simple_unet_improved` na lokální souřadnice. Obě predikce se porovnávají s lokálním CFD patchem. Uložené SHA256 obou checkpointů i zdrojového splitu odpovídají lokálním souborům. Zdroj `data/models/simple_unet_local_wake_v1_validation/evaluation_summary.json` a `case_metrics.csv`, průměr per-case RMSE na 116 fixed test cases. Čísla jsou **globální / lokální**. U je vektorová RMSE `hypot(RMSE_Ux, RMSE_Uy)` z klíčů `*_vector_rmse`. Historické `*_velocity_rmse` má u wake přepsaný význam, jinde označuje velikost rychlosti.

| Oblast | p [m²/s²] | Ux [m/s] | Uy [m/s] | U [m/s] |
|---|---:|---:|---:|---:|
| Patch | 4.872 / 6.437 | 0.453 / 0.481 | 0.362 / 0.726 | 0.588 / 0.879 |
| Wake x/c ≥ 0.9 v patchi | 4.072 / 5.691 | 0.441 / 0.467 | 0.315 / 0.578 | 0.550 / 0.754 |
| TE x/c 0.9–1.1 | 6.375 / 8.429 | 0.472 / 0.510 | 0.439 / 0.931 | 0.662 / 1.071 |
| Wall do 0.05 c | 8.036 / 10.424 | 0.708 / 0.723 | 0.540 / 1.230 | 0.908 / 1.439 |

Lokální model zlepšil vektorovou RMSE ve wake jen u 3/116 cases, u TE 6/116 a u stěny 2/116. Medián relativní změny ve wake odpovídá zhoršení o 36.2 %. Pro úspěch skript požaduje alespoň 88 výher, medián zlepšení nad 10 % a medián změny přesnosti tlaku na patchi lepší než −10 %. Ani hranice více než 58 výher pro smíšený výsledek nebyla dosažena. `classification.txt` uvádí **LOCAL_MODEL_NOT_JUSTIFIED**.

`wake_profile_metrics.csv` má 580 profilů v x/c 1.02, 1.05, 1.10, 1.25 a 1.50. Lokální model lépe zachytil minimum Ux/U_inf u 442 profilů a polohu středu u 414, ale snížil RMSE celého profilu Ux/U_inf jen u 242 a Uy/U_inf u 83. Jemnější export tedy uchoval více struktury, samostatná síť nezlepšila celkovou predikci. Příčinu nelze z této dvojice určit. Změnily se oblast, souřadnice, rozteč i vážení. Fúze globálního a lokálního modelu zůstává možností dalšího experimentu.
