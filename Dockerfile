# Het basisimage: Python 3.13, zoals op mijn laptop. slim, niet alpine (les 8, slide 25).
FROM python:3.13-slim

WORKDIR /app

# Eerst alleen de requirements: deze laag komt uit de cache zolang ze niet verandert.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Dan de code, de config en de data.
COPY configs/ configs/
COPY src/ src/
COPY data/ data/

# Het model trainen tijdens de build: zo zit het model in de image (les 8, slide 37-38).
# Is de log loss slechter dan de grens in de config, dan faalt de build.
RUN python -m src.train

# De versie: GitHub Actions geeft de commit-hash mee. De code leest ze uit de omgeving.
ARG APP_VERSIE=lokaal
ENV APP_VERSIE=$APP_VERSIE

EXPOSE 8000
# Exec-vorm, als lijst (les 8, slide 22). 0.0.0.0, anders bereikt niemand de app.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
