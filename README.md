# Cloud for AI-project: inzetten op thuiswinst?

Schoolproject voor het vak Cloud for AI.

Het model voorspelt voor elke wedstrijd in de Belgische Pro League hoe groot de kans is dat de
thuisploeg wint, als een getal tussen 0 en 1. Met die kans en de odds van Bet365 beslis je of
inzetten de moeite loont.

**Live:** https://thuiswinst-api.onrender.com (zie [Deel 3: live](#deel-3-live))

## Snel starten

Alles vanuit de hoofdmap van de repo (niet vanuit `src/`). Getest met Python 3.13 op Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt  # requirements.txt + pytest, ruff, httpx
python -m src.ververs_data         # haalt het lopende seizoen opnieuw op van football-data.co.uk

pytest                             # 36 tests: data, features, model, winst, API, monitoring
ruff check . ; ruff format --check .
python -m src.train                # traint, vergelijkt 4 modellen (2 baselines + 2 modellen), schrijft models/model.joblib
python -m src.winst                # winstcurve: kiest de drempel op validatie, toont het resultaat op test
python -m src.predict              # kansen voor het lopende seizoen (eerst src.train draaien)
```

De oude seizoenen zitten al in de repo (`data/seizoenen/`). Het lopende seizoen ververs je met
`python -m src.ververs_data`: het script kiest zelf het seizoen op basis van de datum
(vanaf juli het nieuwe seizoen) en overschrijft niets als de download niet klopt.

## Data

- Bron: [football-data.co.uk](https://www.football-data.co.uk/belgiumm.php), gratis CSV per seizoen (B1.csv)
- Seizoenen 2021-22 tot en met 2025-26, plus het lopende seizoen 2026-27
- Eén bestand per seizoen in `data/seizoenen/`, genoemd naar het seizoen (bv. `24-25.csv`)
- Uitleg van de kolommen: `notes.txt` op football-data.co.uk
- Nieuw seizoen: `src/ververs_data.py` maakt vanzelf een nieuw bestand aan (bv. `27-28.csv`).
  In `configs/default.yaml` zet je dan zelf `live` op het nieuwe seizoen

Wat er stuk was en wat ik eraan deed (zie `notebooks/exploratie.ipynb`):

- De bestanden beginnen met een onzichtbaar BOM-teken: inlezen met `utf-8-sig`
- Datums staan als dag/maand/jaar: expliciet `%d/%m/%Y`, anders breekt de tijdsplit
- Een paar wedstrijden zonder odds, ruststand of statistieken: die tellen niet mee waar ze nodig zijn
- "KV Mechelen" en "Mechelen" zijn dezelfde ploeg: samengevoegd in `src/data.py`
- Closing odds (kolommen met een C) zijn pas bij de aftrap bekend: weggelaten (lek)

## Aanpak

- ML-taak: binaire classificatie (thuiswinst ja/nee), doel `thuiswinst` uit `FTR`
- Features: gewogen vorm van beide ploegen over hun vorige 30 wedstrijden (punten, goals voor,
  goals tegen, schoten), thuisploeg min uitploeg. Alleen wedstrijden van vóór de aftrap (`shift(1)`)
- Split in de tijd: train 21-22 t/m 23-24, validatie 24-25, test 25-26
- Beslissing: tip als `kans × odds − 1` groter is dan een drempel, gekozen met de winstcurve

## Metrieken

- ML: log loss (lager = beter)
- Software: up-to-date. Het % voorspellingen dat gemaakt is terwijl de uitslag van elke al
  gespeelde match in de data stond. Doel: 100%. Dit is mijn guardrail (les 6): is de data niet
  up-to-date (meer dan 36 uur niet ververst), dan geeft de API geen tips. Wie kijkt: ikzelf als beheerder.
- Business: winst in € bij €10 per tip, vergeleken met niet inzetten

## Resultaten

| Model (log loss, lager = beter)            | Validatie 24-25 | Test 25-26 |
|--------------------------------------------|-----------------|------------|
| Baseline 1: altijd thuiswinst-% uit train  | 0,686           | 0,675      |
| Baseline 2: kans volgens Bet365            | 0,611           | 0,615      |
| Logistische regressie op vorm              | 0,632           | 0,637      |
| Random forest op vorm                      | 0,631           | 0,651      |

Beide modellen verslaan een vast percentage, maar niet Bet365. Op validatie scoren ze bijna
gelijk; ik kies de logistische regressie omdat ze eenvoudiger is. Op test blijft ze ook beter:
het random forest leerde meer toeval uit train. De winstcurve kiest op validatie
drempel 0,25 (27 tips, +31 euro), maar op test geeft die drempel 12 tips en −24 euro.
Er is dus geen betrouwbare winst tegen de bookmaker.

## Wat waar staat

```
configs/default.yaml   paden, features, split, grenzen. Geen code
src/data.py            seizoenen inlezen en opkuisen
src/ververs_data.py    lopend seizoen downloaden van football-data.co.uk
src/schema.py          Pandera-schema's: GESPEELD (trainen) en KOMEND (voorspellen)
src/features.py        vorm-features, zonder in de toekomst te kijken
src/train.py           split, 2 baselines + logistische regressie + random forest, log loss
src/winst.py           winstcurve en drempel
src/predict.py         model laden en voorspellen
src/api.py             de API (FastAPI): /predict, /health, /monitoring, logboek
src/monitor.py         servicemetrieken en modelmetrieken uit het logboek
src/drift.py           driftdetector (PSI) op de laatste 200 verzoeken
src/verzoeken.py       verzoeken sturen naar de API, gewoon of verschoven
src/gepromoveerd.py    gepromoveerde ploegen apart evalueren
tests/                 tests op data, features, model, winst, API en monitoring
Dockerfile             de image: Python, code, data, en het model wordt erin getraind
.github/workflows/     ci.yml: testen, bouwen, en enkel bij groen deployen
data/seizoenen/        de datasets
notebooks/             data-exploratie
models/                wordt aangemaakt door src.train, niet in git
logs/                  het logboek van de API, niet in git
```

## Deel 3: live

- **URL:** https://thuiswinst-api.onrender.com (opent de documentatie op `/docs`)
- `POST /predict`: kans op thuiswinst voor één match. Odds zijn optioneel:
  - zonder odds: `{"thuisploeg": "Anderlecht", "uitploeg": "Standard"}` → alleen de kans
  - met odds: voeg `odds_thuis`, `odds_gelijk`, `odds_uit` toe → ook of het een tip is
- `GET /health`: modelversie, laatste match in de data, up-to-date ja/nee
- `GET /monitoring`: aantal voorspellingen, latency (mediaan en p95), verdeling van de kansen
- Een ongeldig verzoek (onbekende ploeg, foute odds) geeft een nette 422

Draait op Render (Free, regio Frankfurt) met de image `mendelollevier/thuiswinst-api` van Docker Hub.
Slaapt na 15 minuten zonder verkeer: het eerste verzoek duurt dan ongeveer een minuut.

### Lokaal draaien

```powershell
pip install -r requirements-dev.txt
python -m src.ververs_data          # lopend seizoen ophalen van football-data.co.uk
python -m src.train                 # model trainen
uvicorn src.api:app --reload        # API op http://127.0.0.1:8000/docs
```

Of met Docker:

```powershell
docker build -t thuiswinst-api .
docker run --rm -p 8000:8000 thuiswinst-api
```

### CI/CD (`.github/workflows/ci.yml`)

Bij elke push naar `main` en elke nacht om 5u:

1. `test`: data verversen, ruff, model trainen (faalt boven log loss 0,68), pytest
2. `deploy`: alleen als `test` groen is. Image bouwen, naar Docker Hub met de commit-hash
   als tag, Render laten deployen via een deploy hook

Secrets (`DOCKERHUB_TOKEN`, `RENDER_DEPLOY_HOOK`) staan in GitHub Secrets, niet in de repo.

### Monitoring

```powershell
python -m src.verzoeken http://127.0.0.1:8000              # 200 echte matchen sturen
python -m src.verzoeken http://127.0.0.1:8000 --verschuif  # zonder thuisvoordeel
python -m src.monitor                                      # servicemetrieken uit het logboek
python -m src.drift                                        # PSI op de laatste 200 verzoeken
```

### Gepromoveerde ploegen

`python -m src.gepromoveerd` evalueert matchen mét een gepromoveerde ploeg apart (beloofd in deel 1):

| Deel | Groep | Matchen | Log loss model | Log loss Bet365 |
|---|---|---|---|---|
| validatie 24-25 | met gepromoveerde | 74 | 0,623 | 0,610 |
| validatie 24-25 | zonder | 236 | 0,635 | 0,611 |
| test 25-26 | met gepromoveerde | 67 | 0,665 | 0,652 |
| test 25-26 | zonder | 241 | 0,630 | 0,604 |

Geen vast patroon: op validatie doet het model het iets beter bij gepromoveerde ploegen, op test
slechter. Met ongeveer 70 matchen per groep is dat verschil grotendeels toeval. Het model blijft
wel overal achter Bet365.

## Planning

- Deel 1: projectvoorstel
- Deel 2: data-exploratie en modellen vergelijken
- Deel 3: online zetten op een publieke URL

## Auteur

Mendel Ollevier
