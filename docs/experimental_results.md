# Experimental Results

Stav podle lokálních artefaktů u `main` (`9e85a69` a rozpracovaná Phase B). Cesty jsou od kořene repozitáře. `data/` a `outputs/` jsou ignorované Gitem. Čísla jsou zaokrouhlená až pro tabulky. [Historie](base_overview.md) a [obrázky](figures_inventory.md) doplňují tento přehled.

**Hlavní výsledek.** Pro 116 testovacích cases snížil improved Simple U-Net průměrnou vektorovou RMSE proti V0 o 29.95 %. V samostatném experimentu se 112 testovacími cases snížila fyzika u Phase A V1 pooled RMSE Ux o 12.25 %, ale zvýšila chybu p o 8.66 % a Uy o 8.53 %. Phase B má zatím jen numerické testy a dva smoke kroky.

## Dataset a protokol

| Experiment | Cases | Development nebo train / validation | Fixed test | Evidence |
|---|---:|---|---:|---|
| Starší CPU Simple U-Net | 592 | 473 / 119 | — | `data/models/backup_simple_unet_validation/metrics/validation_summary.json` |
| Historický `clcd_mlp` | 588 | 470, v 5-fold CV 376 / 94 | 118 | `data/models/clcd_mlp/split_metadata.json` |
| Simple U-Net V0, tři ablace, improved | 581 | 465, v 5-fold CV 372 / 93 | 116 | `data/models/simple_unet/fixed_test_split.json` a `split_metadata.json` každé varianty |
| Lokální wake na jiné větvi | 581 | 465, v 5-fold CV 372 / 93 | 116 | [Lokální experiment](highres_local_wake.md) |
| Phase A V0 a V1, Phase B | 558 | 356 / 90 z 446 | 112 | `data/models/unet_pinn/fixed_test_split.json`, `split_membership.json` v A a `outputs/diagnostics/mlp_pinn_preflight/experiment_metadata.json` v B |

[Pipeline](pipeline.md) dokládá 625 sestavených, 609 archivovaných, 581 inspection-OK a [558 physics-ready](pinn_dataset.md) cases. Test je rozdělen podle case ID. Náhodný K-fold ani fixed test negarantují neviděnou geometrii. Pro plné supervised běhy dokládají `cv_results.json`, `hyperparameter_search_results.csv` a `*_airfoil.pt` seed splitu 42, K-fold, jednu konfiguraci bez search, batch 2, lr 0.001 a 30 epoch. Finální fit používá celý development. Phase A vybírá epochu na 90 validačních cases bez dalšího fitu. Opakované analýzy stejného testu nejsou nezávislé replikace.

**Jednotky v celém dokumentu.** MAE a RMSE fyzického p jsou v m²/s², Ux, Uy a vektoru U v m/s. Cl, Cd, R² a normalizovaná MSE jsou bezrozměrné. `Lsup` je numerická hodnota příslušného cíle, u improved zahrnuje i rozdíly derivací podle souřadnic v metrech. Není to fyzická chyba pole. Při průměru přes cases má každá geometrie s danými podmínkami jeden hlas. Pooled metrika sčítá chyby přes všechny platné buňky před dělením a případným odmocněním.

## Simple U-Net a ablation study

Zdroj pro obě tabulky je `data/ablation_logs/ablation_table.csv` a `improvement_vs_baseline.csv`. [Report](../scripts/ablation/report_simple_unet_ablation.py) průměruje `data/models/<experiment>_validation/metrics/validation_metrics_per_case.csv` na stejných 116 test ID. V0 = `simple_unet_V0`, samostatné změny = `simple_unet_ablation_targets`, `simple_unet_ablation_regions` a `simple_unet_ablation_gradient`, kombinace = `simple_unet_improved`. [Implementace a definice oblastí](ml_model.md).

| Varianta | Společná MSE | RMSE p | Ux | Uy | Vektor U | Near-wall U | Wake U | Outer U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | 0.070426 | 6.2973 | 0.4657 | 0.2809 | 0.5465 | 1.6975 | 0.7685 | 0.4455 |
| Targets | 0.047750 | 5.2394 | 0.2937 | 0.2461 | 0.3839 | 1.0300 | 0.4607 | 0.3343 |
| Regions | 0.050214 | 5.5680 | 0.4103 | 0.2335 | 0.4742 | 1.1295 | 0.5261 | 0.4323 |
| Gradient | 0.044257 | 5.2943 | 0.4410 | 0.2075 | 0.4900 | 1.0038 | 0.5587 | 0.4539 |
| Improved | 0.049006 | 5.0778 | 0.2787 | 0.2585 | 0.3828 | 0.8687 | 0.5049 | 0.3415 |

Společná MSE používá po dekódování z-score p/Ux/Uy ze 465 development cases. Vektorová RMSE je odmocnina průměru `ΔUx²+ΔUy²` v dané oblasti jednoho case. Nepoužívá rozdíl velikostí rychlosti. Následuje **pokles chyby v %** podle `100 × (V0 − varianta) / V0`, záporné číslo značí zhoršení.

| Varianta | MSE | p | Ux | Uy | Vektor U | Near-wall | Wake | Outer | Cl MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Targets | 32.20 | 16.80 | 36.93 | 12.40 | 29.76 | 39.33 | 40.05 | 24.96 | −15.81 |
| Regions | 28.70 | 11.58 | 11.91 | 16.88 | 13.24 | 33.46 | 31.53 | 2.96 | 16.65 |
| Gradient | 37.16 | 15.93 | 5.31 | 26.13 | 10.34 | 40.87 | 27.30 | −1.90 | −5.91 |
| Improved | 30.41 | 19.37 | 40.17 | 7.99 | 29.95 | 48.83 | 34.30 | 23.35 | 7.08 |

- Samotné targets dávají nejnižší chybu wake a outer, současně zhoršují Cl. Regions mají nejlepší Cl. Gradient vede ve společné MSE a Uy, zhoršuje outer i Cl.
- Kombinace vede v p, Ux, vektoru a near-wall. Proti V0 zlepšuje near-wall a wake u 116/116 cases, absolutní chybu Cl u 65 ze 116 (`data/ablation_logs/ablation_analysis.json`). Chybějí párové kombinace změn a opakování přes více seedů. Z výsledků nelze izolovat všechny interakce.

### Kontrola agregace

Pooled **MAE / RMSE** přes fluid pixely ze `<experiment>_validation/metrics/validation_summary.json`, klíč `global_pixel_weighted_metrics`. První řádek je samostatný historický holdout s neověřeným počtem epoch. Ostatní řádky jsou fixed test 116. Nativní objective z `<experiment>/cv_results.json` (průměr foldů) a `final_test_metrics.json` (test) se mění s definicí loss.

| Experiment | p | Ux | Uy | Objective CV / test |
|---|---:|---:|---:|---:|
| Backup, validation 119 | 2.9524 / 4.3899 | 0.2073 / 0.3420 | 0.1312 / 0.1802 | — |
| V0 | 4.0792 / 7.0797 | 0.3052 / 0.4742 | 0.1945 / 0.2965 | 0.057232 / 0.070430 |
| Targets | 3.6204 / 5.7412 | 0.1770 / 0.3041 | 0.1782 / 0.2559 | 0.000297 / 0.000377 |
| Regions | 3.7531 / 6.0642 | 0.2934 / 0.4176 | 0.1691 / 0.2443 | 0.050705 / 0.057454 |
| Gradient | 3.6953 / 5.7746 | 0.3436 / 0.4559 | 0.1617 / 0.2173 | 1.080386 / 0.873389 |
| Improved | 3.6803 / 5.5354 | 0.1924 / 0.2886 | 0.2034 / 0.2716 | 0.020969 / 0.018495 |

U improved proti V0 klesá pooled RMSE Uy, ale roste MAE Uy. Testovací objective improved se skládá z `0.00044066 + 0.1 × 0.18054365`. Porovnávat jeho velikost přímo s raw objective V0 by zaměnilo změnu škály za zlepšení modelu.

## Aerodynamické koeficienty

**Přímá regrese.** Historický `clcd_mlp`, test 118 z 588. Zdroj `data/models/clcd_mlp_validation/metrics/validation_summary.json` (`evaluation_split=test`) a `data/models/clcd_mlp/final_test_metrics.json`. Průměrná CV objective 0.089598, test 0.124882 (MSE standardizovaných targetů). Čtyři testovací ID 0068, 0073, 0079 a 0489 jsou dnes vyřazena. Uložený test proto nelze přesně zopakovat s dnešní inspection.

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| Cl | 0.013432 | 0.017106 | 0.9970 |
| Cd | 0.000482 | 0.000780 | 0.7551 |

**Integrace tlaku.** Test 116 z 581. Zdroj `data/models/<experiment>_validation/metrics/aero_coefficients_summary.json` a `aero_coefficients_test.csv`. Reference je OpenFOAM forceCoeffs, porovnání `true_grid_vs_openfoam` pro interpolované CFD a `prediction_vs_openfoam` pro predikci. Sloupce `cl` a `cd` jsou pouze tlakový příspěvek. Definice a experimentální odhad tření viz [ML](ml_model.md).

| Pole | Cl MAE | Cl RMSE | Cl R² | Cd MAE | Cd RMSE | Cd R² |
|---|---:|---:|---:|---:|---:|---:|
| CFD raster (improved evaluace) | 0.008039 | 0.009717 | 0.9989 | 0.002993 | 0.003620 | −5.042 |
| V0 | 0.056310 | 0.066427 | 0.9475 | 0.008896 | 0.011798 | −63.188 |
| Targets | 0.065214 | 0.080504 | 0.9229 | 0.004318 | 0.005251 | −11.714 |
| Regions | 0.046936 | 0.055691 | 0.9631 | 0.005048 | 0.006505 | −18.515 |
| Gradient | 0.059638 | 0.069551 | 0.9425 | 0.005803 | 0.007742 | −26.637 |
| Improved | 0.052323 | 0.062002 | 0.9543 | 0.006917 | 0.009265 | −38.581 |

Už tlak z CFD rastru dává pro Cd záporné R². Ani experimentální součet s třením na tomto rastru nepřinesl spolehlivý odhad (Cd R² −5.168). Rozdíl zahrnuje způsob rekonstrukce a rozdíl mezi tlakovou a celkovou silou. Nelze jej celý připsat ML. Scalar experiment má jinou populaci i target.

## Phase A – řízené U-Net A/B

[Metodika](phase_a_unet_pinn.md). Každý řádek je dvojice **A supervised / B physics**. Kořeny `data/models/unet_pinn_supervised` a `unet_pinn_physics` pro V0, `data/models/unet_improved_supervised` a `unet_improved_pinn` pro V1. U pilotů připojit `/pilot`. Zdroje v každém adresáři jsou `resolved_config.json`, `training_history.json`, `experiment_metadata.json` a podle sloupce `validation_metrics.json` (90) nebo `test_metrics.json` (112). Výběr podle minima validační supervised loss, žádný výběr podle testu.

| Běh | Epoch | Vybraná epocha | Validation Lsup | Test Lsup | Test continuity MSE | Test momentum MSE |
|---|---:|---:|---:|---:|---:|---:|
| V0 pilot | 3 | 3 / 3 | 0.157248 / 0.162979 | 0.156019 / 0.154019 | 0.161470 / 0.056926 | 0.145329 / 0.045023 |
| V0 full | 30 | 29 / 24 | 0.054747 / 0.034926 | 0.052426 / 0.036241 | 0.112538 / 0.013306 | 0.126847 / 0.016452 |
| V1 pilot | 1 | 1 / 1 | 0.094246 / 0.106631 | 0.096900 / 0.110710 | 0.060587 / 0.014870 | 0.158694 / 0.051701 |
| V1 full | 30 | 28 / 28 | 0.018463 / 0.019776 | 0.022062 / 0.023554 | 0.012368 / 0.004511 | 0.026693 / 0.010511 |

`raw_continuity_loss` a `raw_momentum_loss` jsou průměry maskovaných bezrozměrných MSE přes batche, momentum sčítá x a y. Historické křivky RMS odmocňují až tento průměr. V0 používá jiné targety i konvekci než V1. V0 full snižuje testovací Lsup zhruba o 30.9 %. Testovací z-score MSE p/Ux/Uy je u A 0.071245/0.015462/0.070572 a u B 0.052013/0.010857/0.045851. Tyto V0 JSON neobsahují pooled fyzické RMSE. U V1 full testovací Lsup roste o 6.8 %.

### V1 – fyzická pole

Pooled RMSE p/Ux/Uy z `validation_metrics.json` na 90 cases po jedné epochě činí A 13.174/0.7755/0.8253 a B 18.575/0.8854/0.9559. Po výběru epochy 28 v plných bězích A 5.5492/0.3433/0.2713 a B 5.9713/0.2943/0.2950. Pilot s horšími třemi veličinami tedy nepředpověděl konečný výsledek Ux.

Následující tabulky pocházejí z `outputs/diagnostics/unet_improved_pinn_v1/tables/`, **fixed test 112**, epocha 28. `regional_error_summary.csv` agreguje buňky fluid AND interpolation-valid. V závorce je počet cases s nižší MAE u B. Near-airfoil je zde obdélník, v trénovacím JSON pás u stěny. Tyto lokální metriky nejsou zaměnitelné.

| Oblast | Pole | MAE A / B | RMSE A / B | Lepší B |
|---|---|---:|---:|---:|
| Full | p | 3.6694 / 3.8887 | 5.6626 / 6.1527 | 38 |
| Full | Ux | 0.2176 / 0.1841 | 0.3519 / 0.3088 | 94 |
| Full | Uy | 0.2087 / 0.2174 | 0.2751 / 0.2986 | 44 |
| Near-airfoil | p | 6.4135 / 7.3000 | 9.1023 / 10.4773 | 26 |
| Near-airfoil | Ux | 0.4457 / 0.3547 | 0.6294 / 0.5373 | 110 |
| Near-airfoil | Uy | 0.3098 / 0.3662 | 0.3987 / 0.4829 | 31 |
| Wake | p | 2.3358 / 2.8594 | 3.2936 / 4.3145 | 15 |
| Wake | Ux | 0.2692 / 0.2240 | 0.4468 / 0.4303 | 73 |
| Wake | Uy | 0.2398 / 0.2222 | 0.3023 / 0.3064 | 59 |
| Outer | p | 3.0676 / 3.1088 | 4.4826 / 4.5145 | 55 |
| Outer | Ux | 0.1510 / 0.1355 | 0.2094 / 0.1944 | 84 |
| Outer | Uy | 0.1797 / 0.1808 | 0.2300 / 0.2307 | 52 |

Ve wake se MAE Uy snížila, zatímco RMSE mírně vzrostla. Průměrná podepsaná chyba Ux přes cases v celé oblasti se posunula z −0.150 na −0.030 m/s, ale průměr maximálních absolutních chyb vzrostl ze 7.18 na 8.69 m/s. Pro tlak se zmenšilo průměrné rozpětí ve wake (CFD 55.85, A 52.91, B 45.71 m²/s², `extrema_per_case.csv`). Jde o pozorované souvislosti.

### V1 – rezidua a gradienty

`physics_residual_summary.csv`, stejných 112 cases, maska `physics_valid_mask`. Každá buňka tabulky je **CFD raster / A / B**, aritmetický průměr bezrozměrných RMS jednotlivých cases. Všechny tři zdroje používají stejné referenční nut.

| Oblast | Continuity | Momentum x | Momentum y |
|---|---:|---:|---:|
| Full | 0.04032 / 0.11014 / 0.06663 | 0.05865 / 0.13805 / 0.07454 | 0.02704 / 0.08456 / 0.06887 |
| Near-airfoil | 0.08704 / 0.22612 / 0.13656 | 0.12354 / 0.28459 / 0.15233 | 0.05859 / 0.17380 / 0.14085 |
| Wake | 0.11068 / 0.19738 / 0.10129 | 0.14431 / 0.26034 / 0.14029 | 0.06452 / 0.08622 / 0.07815 |
| Outer | 0.00306 / 0.03982 / 0.02400 | 0.00323 / 0.04615 / 0.02370 | 0.00260 / 0.03414 / 0.02750 |

B snižuje všechna uvedená rezidua vůči A. Ve wake má i nižší průměr continuity a momentum x než interpolovaná reference. Přesto se zhoršil tlak u 97 ze 112 cases ve wake. Kartézské reziduum proto samo nestačí pro výběr modelu.

`outputs/diagnostics/unet_improved_pinn_gradients/report.md` a `tables/gradient_similarity_summary.csv`, **20 validačních cases**, 10 batchů po dvou, oba checkpointy v epoše 28. Poměr norem a kosinus jsou bezrozměrné, normy se vztahují k parametrům sítě.

| Model | Průměr normy supervised | Physics | Průměr poměrů physics/supervised | Průměrný kosinus | Záporné batche |
|---|---:|---:|---:|---:|---:|
| A | 0.183258 | 0.108519 | 0.5979 | 0.2657 | 0/10 |
| B | 0.311404 | 0.065754 | 0.2508 | 0.1206 | 0/10 |

U B měl samotný data člen proti continuity záporný kosinus v 6/10 batchů. Poměr průměrných norem váženého gradient matching a data členu je 6.98 u A a 14.61 u B. Detail [diagnostiky](phase_a_unet_pinn.md) rozlišuje globální a lokální konflikt.

## Náklady a úroveň ověření

| Běh | Čas [s] | Peak allocated / reserved [MiB] | Rozsah a zdroj |
|---|---:|---:|---|
| Historický CPU / GTX 1070 Ti | 3255 / 312 | — | [3 epochy U-Netu](benchmark_cpu_gpu_cuda.md), split nedoložen |
| Targets / regions / gradient | 7484 / 7736 / 7571 | — | `data/ablation_logs/run_status.json`, CV, fit a evaluace 581 cases |
| V0 A / B full | 1403 / 1456 | 1051 / 1232 a 1051 / 1252 | `experiment_metadata.json` v adresářích V0 výše |
| V1 A / B full | 1868 / 1909 | 1093 / 1350 a 1094 / 1350 | `experiment_metadata.json` v adresářích V1 výše |
| Phase B physics smoke | 10.828 | 116.19 / 138 | `outputs/diagnostics/mlp_pinn_preflight/experiment_metadata.json`, dvě aktualizace na dvou train cases |

U Phase A čas pokrývá trénink a průběžnou validaci, paměť také následnou evaluaci. Každý plný běh kontroloval gradienty v 5340 trénovacích batchích. [GPU preflight](unet_pinn_gpu_preflight.md) je samostatný krok. Časy různých protokolů nejsou benchmarkem architektur.

- `data/models/clcd_mlp/smoke_test/cv_results.json` dokládá randomized search se dvěma kandidáty a dvěma foldy. `simple_unet_V0/smoke_test` a `simple_unet_improved/smoke_test` jsou také technické zkoušky. Do tabulek plných běhů nevstupují.
- Pro původní `data/models/rans_pinn_airfoil.pt` je dostupný graf loss, bez doložených srovnatelných testovacích metrik. [High-resolution wake](highres_local_wake.md) má vlastní referenci i vyhodnocení.
- [Phase B](phase_b_coordinate_mlp.md) má pro `mlp_pinn_physics` v `outputs/diagnostics/mlp_pinn_preflight/training_history.json` hodnoty total loss 0.009538 a 0.007257, normalizovaná continuity MSE 0.000177 a 0.000680. Žádná validation ani test metrika, uložený pilot či produkční checkpoint nebyly nalezeny. Dva kroky nedokládají generalizaci.
