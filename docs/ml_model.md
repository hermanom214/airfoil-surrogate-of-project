# ML Models and Reproducible Training

## Modely

| Model | Vstup | Výstup | Účel |
|---|---|---|---|
| `simple_unet` | `(B, 5, H, W)` | `(B, 3, H, W)` | baseline pro `[p, Ux, Uy]` |
| `rans_pinn` | `(B, 5, H, W)` | `(B, 3, H, W)` | convolutional model s data + PDE residual loss |
| `clcd_mlp` | `(B, 5)` | `(B, 2)` | regrese `[Cl, Cd]` |
| `unet_pinn` | `(B, 5, H, W)` | `(B, 3, H, W)` | [Phase A](phase_a_unet_pinn.md), A/B nad RANS datasetem |
| `mlp_pinn` | xy + podmínky, 7 features | `(N, 3)` | [Phase B](phase_b_coordinate_mlp.md), bodová regrese s autograd |

Architektury spojuje [build_model](../src/ml_models.py). Pořadí polí po dekódování je `[p, Ux, Uy]`.

`simple_unet` je encoder-decoder se skip connections. `rans_pinn` je fully convolutional síť a během tréninku přidává maskované continuity/momentum residuals po nakonfigurovaném warmupu. `clcd_mlp` je plně propojená síť s konfigurovatelnými hidden layers a dropoutem.

## Datasety a filtrování

[src/ml_dataset.py](../src/ml_dataset.py) hledá `flow_fields_output/*/*.npz`. [src/ml_clcd_dataset.py](../src/ml_clcd_dataset.py) hledá `flow_fields_output/case_*` a v nich nakonfigurovaný `forceCoeffs.dat`.

Scalar feature order:

```text
camber_percent, camber_position_tenths, thickness_percent, aoa_deg, inlet_velocity
```

Scalar target order je `Cl, Cd`. Parser vynechává nečíselné a non-finite řádky, požaduje nejméně 100 validních řádků a zprůměruje posledních `tail_window` řádků (aktuálně 200). Features i targety scalar MLP používají tréninkový z-score, síť `ClCdMLP` má dvě skryté vrstvy 64/64 s ReLU, dropout 0 a MSE na normalizovaných koeficientech. Oba datasety vynechávají cases označené jako nevyhovující v inspection výsledcích.

`AirfoilFlowDataset` skládá `[fluid_mask, x_norm, y_norm, AoA_norm, U_inf_norm]`. Souřadnice se standardizují na vlastní mřížce, AoA a rychlost podle tréninkové části. Konstantní kanály podmínek pokrývají celý raster 320 × 640. Geometrii nese maska. `PinnFlowDataset` se stejnými obrazovými vstupy přidává metadata, pole turbulence a masky pro výpočet loss.

## Vývoj Simple U-Netu

`SimpleUNet` má tři úrovně encoderu 32/64/128, vždy dvě konvoluce 3 × 3 s ReLU a max pooling 2 × 2, bottleneck 256 a symetrický decoder s transponovanými konvolucemi a konkatenací skip connections. Výstupní konvoluce 1 × 1 vrací tři kanály. Architektura zůstala v ablacích stejná.

| Změna | Motivace a implementace | Ověření na fixed testu 116 |
|---|---|---|
| Baseline `simple_unet_V0` | `raw` znamená z-score každého fyzického kanálu podle tréninkových fluid buněk. `masked_mse` dělí součet čtverců chyb počtem fluid buněk × 3. | Průměrná RMSE vektoru je 1.698 m/s u stěny a 0.445 m/s v outer. Většina pixelů leží mimo malé oblasti s největší chybou. |
| `simple_unet_ablation_targets` | Odstranit vliv základního proudu a změny škály s rychlostí. Nondimensional perturbation bez dalšího z-score targetů. | Nejnižší wake RMSE 0.461 m/s, ale tlakové Cl MAE roste o 15.8 %. |
| `simple_unet_ablation_regions` | Zvýšit podíl stěny a wake na chybě raw targetů. Váhy mění relativní příspěvek buněk při stejném samplingu. | Cl MAE klesá o 16.6 %, outer RMSE jen o 3.0 %. |
| `simple_unet_ablation_gradient` | Vedle hodnot raw targetů hlídat i strmé prostorové změny. Přidává centrální diference. | Společná MSE klesá o 37.2 %, outer RMSE roste o 1.9 %. |
| `simple_unet_improved` | Spojit všechny tři úpravy. Výchozí profil `experiments.simple_unet`. | Nejmenší průměrná RMSE vektoru a near-wall. Samotné targets jsou lepší ve wake. Stejnou supervizi přebírá Phase A V1. |

Zdroje hodnot a úplné [výsledky ablace](experimental_results.md) vycházejí z `data/ablation_logs/`. Samostatné varianty rozkládají kombinaci na jednotlivé zásahy. Nejde o postupně kumulované kroky.

### Transformace a loss

[ml_supervised.py](../src/ml_supervised.py) a [ml_training.py](../src/ml_training.py) používají pro `nondimensional_perturbation` tyto vztahy.

```text
p* = (p − p_inf)/(0.5 U_inf²)      p  = p_inf + 0.5 U_inf² p*
u* = (Ux − U_inf)/U_inf            Ux = U_inf (1 + u*)
v* = Uy/U_inf                      Uy = U_inf v*
w = fluid × (1 + 3 wall + 3 wake)
Ldata = sum(w × sum_channels(error²)) / (3 × sum(w))
Lgrad = mean_channels,valid((Δ∂x)² + (Δ∂y)²)
Lsup = Ldata + 0.1 Lgrad
```

`p_inf=0`, p v m²/s², U v m/s. Wall je eukleidovská vzdálenost od solid pixelů podle `distance_transform_edt` s fyzickým krokem, do 0.05 c. Wake leží v soustavě profilu po zpětné rotaci o +AoA, `x/c ∈ [0.9,1.75]` a `abs(y/c) ≤ 0.20`. Outer je zbytek fluid oblasti. Váhy jsou 1/4/4/7 pro běžnou buňku, wall, wake a překryv. `Δ∂` označuje rozdíl derivací predikce a targetu v tréninkové reprezentaci. Střed i čtyři axiální sousedé musí být fluid. Dělí se `2 dx` nebo `2 dy` v metrech, váhy kanálů jsou 1/1/1, regionální váhy se uplatní pouze na Ldata. Změna rozlišení nebo škály targetů proto mění i relativní účinek gradient loss.

### Původní RANS PINN

`PhysicsInformedCNN` (`rans_pinn`, commit `1c64a3d`) používá 3 × 3 konvoluce, Tanh, `hidden_channels=128`, `depth=6`. Přidává k masked MSE po denormalizaci součet MSE divergence a obou složek `(U·∇)U + ∇p − ν ΔU`. Trénovací cesta nedodává `nu_t`. Rezidua jsou rozměrová, maska je erodována o pixel. Při aktuálním `warmup_epochs=30` a `training.epochs=30` zůstává koeficient fyziky po celý běh nulový. `weight=1e−8` se uplatní až od 31. epochy. Nastavení původního checkpointu nelze odvodit z dnešního YAML. Potřeba zahrnout proměnné nut a srovnatelné škály vede k [RANS datasetu](pinn_dataset.md) a [Phase A](phase_a_unet_pinn.md).

## Experiment protocol

[scripts/train_ml_model.py](../scripts/train_ml_model.py) používá následující protokol pro supervised modely, původní CNN a obecný profil `unet_pinn`:

1. načte dataset a jeho stabilní case ID;
2. vytvoří nebo načte `fixed_test_split.json`;
3. test cases úplně vyřadí z výběru modelu;
4. na development části provede holdout nebo CV;
5. normalizaci fituje zvlášť pouze na training indices každého foldu;
6. vybere nejlepší hyperparametry podle validačního objective;
7. finální model trénuje na celé development části s nově fitovanou normalizací;
8. spočítá finální metriky na fixed test setu a uloží checkpoint.

Strategie `none` vypíná hledání hyperparametrů, nikoli automaticky CV. CV řídí model-specific `experiments.<model>.data_split.cv_enabled` nebo CLI přepínače. `--single-run` explicitně vypíná CV a vyžaduje search strategy `none`.

Podporované strategie:

- split/CV: `kfold`, `group_kfold_naca`;
- search: `none`, `randomized`, `manual_coarse`.

Pokud se změní dataset fingerprint, existující fixed split se automaticky nepřepíše. Novou test populaci lze vytvořit pouze pomocí `--regenerate-split` nebo odpovídajícího config flagu.

K-fold promíchává cases. `group_kfold_naca` ponechá všechny podmínky stejného NACA kódu v jednom validačním foldu, rozdělení fixed testu se tím nemění. Search vyžaduje zapnuté CV. `randomized` vybírá z prostoru daného modelu (u Cl/Cd např. lr, batch, weight decay, dropout a šířky), `manual_coarse` prochází zadané konfigurace. Nejnižší průměr objective přes foldy vyhrává, shodu řeší nižší config ID. Seed foldu je split seed + ID foldu, finální seed je split seed + 10000. Finální váhy jsou po poslední epoše. Řízená Phase A místo toho ukládá nejlepší validační epochu.

## CLI a ochrana artefaktů

```powershell
python -m scripts.train_ml_model --help
python -m scripts.train_ml_model --model simple_unet --experiment-config simple_unet_ablation_targets --preflight-only
python -m scripts.train_ml_model --model rans_pinn --single-run --search-strategy none --device cpu --smoke-test
```

Druhý příkaz při již uložené ablaci skončí ochranou cíle. Třetí je příklad skutečného krátkého trénování do volné cesty. `--device auto|cpu|cuda` přepisuje config (výchozí cuda, při nedostupnosti chyba). `--smoke-test` omezuje počet epoch, kandidátů a foldů na nejvýše 2. `--preflight-only` končí před trénováním, může však vytvořit split.

- `--model` určuje architekturu a základní split, `--experiment-config` vybírá klíč pod `experiments`. Pro další ablace se používají klíče z tabulky. `--cross-validation --cv-strategy group_kfold_naca` přepne typ CV. CLI modelu přijme i `mlp_pinn`, bodový dataset a trénink však poskytuje jen `scripts.train_mlp_pinn`.
- `scripts.train_ml_model` odmítne existující výstupní složku a chrání přímo `simple_unet_V0` i `simple_unet_improved`. Samotné `--model simple_unet` tedy plný běh nyní nespustí ani v novém checkoutu. Opakování vyžaduje samostatný profil s vlastním volným `output_name`. I u scalar modelu koliduje existující složka se splitem.
- Kontrola počtů vyžaduje 446/112 pro `unet_pinn`, jinak 465/116. Starý scalar split 470/118 je nekompatibilní. `--regenerate-split` může nahradit nekompatibilní rozdělení a změnit srovnávací základ.

## Artefakty

Produkční výstup je `data/models/<output_name nebo model_name>/`, smoke přidává `smoke_test/`. Split zůstává v `data/models/<model_name>/fixed_test_split.json`. Složka experimentu obsahuje `<model_name>_airfoil.pt`, `split_metadata.json`, `cv_results.json`, `hyperparameter_search_results.csv` a `final_test_metrics.json`. Checkpoint nese architekturu, váhy, normalizaci, identitu dat, split, konfiguraci a runtime. Pro A/B platí [jiný formát](phase_a_unet_pinn.md).

## Evaluace

```powershell
python -m scripts.evaluate_ml_model --model simple_unet --experiment-name simple_unet_improved --device auto
python -m scripts.evaluate_ml_model --model simple_unet --experiment-name simple_unet_V0 --device auto
python -m scripts.evaluate_clcd_model --device auto
```

Evaluátory zapisují grafy, per-case CSV a summary JSON do `data/models/<experiment>_validation/`. Před opakováním zachovejte staré výstupy. Bez `--experiment-name` hledá spatial evaluace pro Simple U-Net adresář `simple_unet` a může sáhnout po legacy souboru v kořeni `data/models/`. Explicitní volba tento fallback nepoužije. U checkpointů s `test_case_ids` se hodnotí fixed test, u starších existuje fallback na validation. Scalar evaluátor při chybějících test ID skončí chybou, což se týká uloženého [historického splitu](experimental_results.md).

## Cl a Cd z polí

[aero_coefficients_from_fields.py](../src/aero_coefficients_from_fields.py) rekonstruuje otočený povrch (520 bodů na stranu) a vnější normály segmentů. Ve vzdálenosti `1.5 h`, `h=max(dx,dy)`, interpoluje p a počítá `Cp=(p−p_inf)/(0.5 U_inf²)`. Síla `−Σ Cp n Δs × span/Aref` se promítá do +y pro Cl a +x pro Cd. Hustota u kinematického tlaku odpadá.

Experimentální tření vychází z lineárního fitu tečné rychlosti přes no-slip počátek a vzorky v 1.5, 2.5, 3.5 a 4.5 h. Kartézský raster neobsahuje skutečné smykové napětí na stěně. [Evaluace](../src/aero_coefficients_evaluation.py) odděluje tlak a experimentální součet, porovnává interpolované CFD s OpenFOAMem, predikci s OpenFOAMem i predikci s rastrem. Přímý `clcd_mlp` obchází rekonstrukci polí, neposkytuje ale lokální proudění.
