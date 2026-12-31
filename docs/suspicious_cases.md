# Podezřelé cases

Původní poznámky z vizuální kontroly jsou zachované níže. Všech sedm ID patří do rozdílu mezi starším splitem `clcd_mlp` (588) a `simple_unet` (581). Dnes mají v `data/pictures_inspect_flow/inspect_plausibility.csv` stav `manual_status=nOK`. Úplný [seznam v kódu](../scripts/inspect_flow_npz.py) obsahuje 17 manuálních výjimek. Zbylých deset má ID 0104, 0105, 0249, 0354, 0453, 0494, 0603, 0604, 0610 a 0620.

Pro rozhodnutí používejte `overall_status` a `overall_reason`, včetně automatických kontrol v [pipeline](pipeline.md). Obrázky polí leží v `data/pictures_inspect_flow/<case_id>.png` a historie reziduí v podadresáři `residuals/`. Detaily 0073 popisuje [CFD audit](cfd.md).

## Původní poznámky

```text
case0073 - velocity field
case0068 - velicity field
case0079 - ?
case0489 - velocity field
case0227 - velocity field
case0248 - velocity field
case0458 - velocity field mirne oscilujici
```
