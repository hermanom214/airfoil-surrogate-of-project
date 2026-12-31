# Historický CPU/GPU benchmark

Naměřený čas tří epoch U-Netu:

| Device | 3 epochy | Přibližně 1 epocha |
|---|---:|---:|
| CPU | 54 min 15 s (3255 s) | 18 min 5 s |
| GTX 1070 Ti | 5 min 12 s (312 s) | 1 min 44 s |

Naměřený speedup byl `10.43×`. Jde o historický záznam v tomto dokumentu. Dataset, split, verze loss a samostatné měření I/O nejsou doložené. Ze samotného poměru časů nelze určit podíl HDD.

## Podmínky nového benchmarku

Následující příklady vyžadují dva samostatné profily v `experiments` s vlastními volnými `output_name` a jinak shodnou konfigurací. Jména `bench_cpu` a `bench_cuda` jsou návrh, v dodaném YAML nejsou. Výchozí `simple_unet_improved` je chráněný. Skript kromě finálního fitu provádí i holdout, takže čas celého procesu nelze dělit třemi a vydávat za čas epochy.

```powershell
python -m scripts.train_ml_model --model simple_unet --experiment-config bench_cpu --device cpu --epochs 3 --single-run --search-strategy none
python -m scripts.train_ml_model --model simple_unet --experiment-config bench_cuda --device cuda --epochs 3 --single-run --search-strategy none
```

Oba běhy musí používat stejný dataset, fixed split, hyperparametry a softwarové prostředí. Dobu fitu měřit odděleně od načtení, holdoutu a evaluace. [Phase A](experimental_results.md) uvádí délku trénování včetně průběžné validace a paměťové špičky.
