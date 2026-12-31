# Phase A – U-Net PINN

## Cíl a protokol A/B

Původní [PhysicsInformedCNN](ml_model.md) nedostávala referenční turbulentní viskozitu. Phase A ověřuje, zda na stejné architektuře `SimpleUNet` pomůže přidání reziduí s prostorově proměnnou `nut`. [PinnFlowDataset](../src/unet_pinn.py) dodává p, U a turbulence na stejné mřížce. Síť dostává jen masku, x, y, AoA a U_inf. Pro samotnou predikci p a U nepotřebuje řešit SST. Pro vyčíslení zde definovaného rezidua je potřeba referenční nut.

| Verze | A, supervised | B, physics | Supervised část |
|---|---|---|---|
| V0 | `unet_pinn_supervised` | `unet_pinn_physics` | průměr tří maskovaných MSE raw z-score |
| V1 | `unet_improved_supervised` | `unet_improved_pinn` | perturbace, vážená data + 0.1 gradient matching |

Soubory `data/models/<profil>/resolved_config.json` a `experiment_metadata.json` dokládají stejný základ uvnitř dvojice. Adam, lr 0.001, weight decay 0, bez scheduleru, batch 2, seed modelu i pořadí dat 42. A minimalizuje `Lsup`, B `Lsup + 0.1 Lc + 0.1 Lm` od začátku. A může při trénování fyziku přeskočit. Nulové zástupné hodnoty takového kroku nejsou měřená rezidua. Při evaluaci se fyzika počítá pro obě ramena.

[Runner](../scripts/train_unet_pinn_ab.py) vyžaduje `data/models/unet_pinn/fixed_test_split.json` s 558 cases. Z development části sestaví holdout 356/90, normalizaci fituje na 356 train. Ukládá nejlepší epochu podle validační `supervised_loss` (V1 má výběrové pravidlo `improved_supervised_loss`). Vybraný checkpoint znovu hodnotí na validation a 112 test cases. Žádné CV, search ani refit na 446. Obecný `train_ml_model --model unet_pinn` má vlastní profil `unet_pinn_phase_a` a jiný protokol.

## Fyzikální člen

[První revize](unet_pinn_review_fixes.md) odstranila duplicitní gradient 2k/3 při použití modifikovaného kinematického tlaku. Současně odstranila druhou erozi již připravené masky. Zvětšil se tak počet bodů u stěny. Změnu reziduí mezi těmito revizemi nelze připsat pouze rovnici.

Pro `U=(u,v,0)` po dekódování do fyzických jednotek platí v dnešním [rans_residuals](../src/unet_pinn.py) následující vztahy.

```text
Rc = div U
T  = (nu + nut) [grad U + (grad U)^T − (2/3) Rc I]
Rm = (U · grad) U + U Rc + grad p − div T
Lc = mean_mask((Rc c/U_inf)²)
Lm = mean_mask((Rmx c/U_inf²)² + (Rmy c/U_inf²)²)
```

Rc má jednotku 1/s, Rm m/s². Člen s třetinou stopy zůstává trojrozměrný. Viskozita je uvnitř derivace, k a omega se do operátoru nedosazují. Centrální diference v x a y a vnořené derivace napětí vyžadují poloměr dva pixely. `evaluation_mask` použije `physics_valid_mask` s vyloučením dvou krajních řad a sloupců. Rezidua nemají dodatečnou váhu wall/wake. Jde o spojitou aproximaci na kartézském rastru, odlišnou od bilance toků na stěnách buněk OpenFOAMu.

**Důležitá změna mezi verzemi.** Kód V0 v `5e76a26` počítal advektivní konvekci bez `U Rc`. V1 (`a90cd0f`) přidala tento člen pro konzervativní tvar. U numericky nenulové divergence se obě definice liší. V0 metadata neobsahují identifikátor operátoru, V1 uvádí `conservative_continuum_modified_pressure_v1`. Historický vzorec V0 vychází z historie kódu. Nové vyčíslení starého checkpointu dnešním operátorem musí být označeno samostatně.

## Vývoj a výsledky

1. [Jednokrokový CUDA preflight](unet_pinn_gpu_preflight.md) ověřil backward a paměť pro batch 2. Následoval tříepochový V0 pilot. V dnešním YAML je `pilot_epochs=2` pro V0. Skutečné tři epochy dokládají obě `pilot/training_history.json`.
2. **V0 full** ověřila základní přidanou hodnotu fyziky vůči raw supervizi. Uložená testovací supervised MSE na 112 cases klesla z 0.05243 na 0.03624. Cílem V1 bylo zopakovat kontrolu proti silnější variantě z ablace.
3. [V1 pilot](phase_a_v1_review_pilots.md) měl po jedné epoše menší rezidua B a horší validační RMSE všech tří polí. Následovaly dvě plné 30epochové série. Obě zvolily epochu 28. Na testu se zlepšilo Ux, zhoršily se p a Uy. [Výsledky](experimental_results.md) uvádějí zdrojové soubory, chyby i paměť pro každý běh.
4. **Diagnostika polí** porovnala predikce s CFD stejným operátorem. Ve wake má B nižší průměrná rezidua kontinuity a x-hybnosti i než raster CFD. Rozsah p a Uy je současně menší. To motivovalo kontrolu gradientů jednotlivých členů.
5. **Diagnostika gradientů** neukázala trvalý protisměr celé supervised a physics loss na vybraných checkpointech. Konflikt jednotlivých členů se ale vyskytuje. [Phase B](phase_b_coordinate_mlp.md) zkouší jinou reprezentaci a prostorové derivace přes autograd. Její přesnost zatím nelze posoudit.

## Masky a interpretace

| Výpočet | Podpora | Význam regionu |
|---|---|---|
| Supervised loss, `pooled_*` v trénovacím JSON V1 | `fluid_mask` | `near_airfoil` je pás do 0.05 c podle raster masky |
| `diagnose_unet_improved_pinn.py`, chyby polí | fluid AND interpolation-valid | `near_airfoil` je v soustavě profilu x/c od −0.20 do 1.20 a abs(y/c) ≤ 0.30 |
| Tatáž diagnostika, rezidua | physics-valid | stejné obdélníky, jiná podpora |
| [Historický audit](pinn_continuity_audit.md) | physics-valid na 565 cases | near-wall podle SDF do 0.02 c, samostatná definice wake |

V1 používá wake x/c od 0.90 do 1.75, abs(y/c) ≤ 0.20, outer vylučuje obě oblasti. Near-airfoil a wake se překrývají. Například u A V1 má testovací RMSE p v pásu 11.379 m²/s² (`test_metrics.json`), v obdélníku 9.102 m²/s² (`regional_error_summary.csv`). Změna výběru buněk vysvětluje, proč nejsou tato čísla stejnou metrikou.

[scripts/diagnose_unet_improved_pinn_gradients.py](../scripts/diagnose_unet_improved_pinn_gradients.py) měří na 20 validačních cases oba modely se stejnými diagnostickými vahami. Porovnává normy a kosiny v prostoru parametrů, samostatné řezy výstupní konvoluce `out` a derivace loss podle hodnot výstupního tensoru v regionech. Poslední veličina je odlišná od prostorového gradientu pole. Continuity nezávisí přímo na tlakovém kanálu, kosinus s jeho nulovým gradientem není definován. U B má tlaková hlava pro data versus momentum průměrný kosinus −0.1241, pro gradient matching versus momentum +0.6617 (`outputs/diagnostics/unet_improved_pinn_gradients/report.md`). Směr celé loss tak může skrýt protichůdné členy. Lokální gradient v epoše 28 neurčuje průběh optimalizace Adam ani příčinu změny tlaku.

## CLI a artefakty

Příklady trénování platí pro připravený split a volné výstupní adresáře. `--pilot-epochs` vyžaduje `--pilot`. Plný běh dovolí zachovat existující podadresář `pilot/`, existující výsledky běhu odmítne i při `--preflight-only`.

```powershell
python -m scripts.train_unet_pinn_ab --experiment unet_pinn_supervised --pilot --pilot-epochs 3
python -m scripts.train_unet_pinn_ab --experiment unet_pinn_physics --pilot --pilot-epochs 3
python -m scripts.train_unet_pinn_ab --experiment unet_improved_supervised --device cuda
python -m scripts.train_unet_pinn_ab --experiment unet_improved_pinn --device cuda
```

Pro existující plné dvojice lze porovnat uloženou historii bez trénování. U pilotů potřebuje `compare_unet_pinn_ab` kromě `--pilot` i explicitní cesty.

```powershell
python -m scripts.compare_unet_pinn_ab
python -m scripts.compare_unet_pinn_ab --improved
python -m scripts.compare_unet_pinn_ab --improved --pilot --supervised-dir data/models/unet_improved_supervised/pilot --physics-dir data/models/unet_improved_pinn/pilot
```

[Validátor](../src/unet_pinn_reporting.py) kontroluje metadata, pořadí epoch, split, inicializaci a checkpoint `unet_pinn_airfoil.pt`. `compare_unet_pinn_fields.py` vybírá standardně 8 reprezentativních test cases. `report_unet_pinn_ab_full.py` podporuje samostatnou validační reevaluaci V0. `report_unet_improved_pinn_ab.py` zpracovává historii V1 v `outputs/experiments/unet_improved_pinn_ab/`. Plná diagnostika 112 cases leží v `outputs/diagnostics/unet_improved_pinn_v1/`. [Výběr grafů](figures_inventory.md) popisuje, které příklady jsou záměrně extrémní.
