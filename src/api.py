"""Het model achter een endpoint (les 7).

Lokaal starten: uvicorn src.api:app --reload
Daarna: http://127.0.0.1:8000/docs
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Annotated, Self

import joblib
import pandas as pd
from fastapi import Body, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .config import alle_features, laad_config
from .data import laad_seizoenen
from .features import VORMKOLOMMEN, vorm_nu
from .monitor import lees_logboek, samenvatting

# Alles één keer laden bij het opstarten, niet bij elk verzoek (les 7, slide 14).
CFG = laad_config()
MODEL = joblib.load(CFG["model"]["pad"])
DATA = laad_seizoenen(CFG["data"]["pad"])
VORM = vorm_nu(DATA)
# Alleen ploegen van het lopende seizoen: een gedegradeerde ploeg heeft oude vorm.
PLOEGEN = sorted(DATA.loc[DATA["seizoen"] == CFG["split"]["live"], "HomeTeam"].unique())

# De versie komt uit de omgeving, niet uit de code (les 9, slide 30).
VERSIE = os.environ.get("APP_VERSIE", "lokaal")

# Het logboek: één JSON-regel per verzoek, naar een bestand én naar de console.
# De console is wat je op Render onder "Logs" ziet (les 10, slide 29).
CFG["log"]["pad"].parent.mkdir(parents=True, exist_ok=True)
LOG = logging.getLogger("voorspellingen")
LOG.setLevel(logging.INFO)
LOG.addHandler(logging.FileHandler(CFG["log"]["pad"], encoding="utf-8"))
LOG.addHandler(logging.StreamHandler())


def schrijf_log(**velden) -> None:
    velden = {"tijd": datetime.now(timezone.utc).isoformat(timespec="seconds"), **velden}
    LOG.info(json.dumps(velden, ensure_ascii=False))


def uren_oud() -> float | None:
    """Hoeveel uur geleden de data ververst is. None als niemand het ooit opschreef."""
    try:
        status = json.loads(CFG["data"]["status"].read_text())
        ververst = datetime.fromisoformat(status["ververst_op"])
    except (FileNotFoundError, KeyError, ValueError):
        return None
    return (datetime.now(timezone.utc) - ververst).total_seconds() / 3600


def is_up_to_date() -> bool:
    """De softwaremetriek: is de data vers genoeg om een tip op te baseren? (les 6, slide 23)"""
    oud = uren_oud()
    return oud is not None and oud <= CFG["data"]["max_uren_oud"]


app = FastAPI(title="Thuiswinst-tips Pro League", version=VERSIE)


@app.exception_handler(RequestValidationError)
async def log_geweigerd(request: Request, fout: RequestValidationError):
    """Een geweigerd verzoek komt ook in het logboek: het aantal 422's is een inputmetriek
    (les 10, slide 7). Daarna het gewone, nette 422-antwoord van FastAPI."""
    schrijf_log(status=422, fouten=[f["msg"] for f in fout.errors()], modelversie=VERSIE)
    return await request_validation_exception_handler(request, fout)


class Wedstrijd(BaseModel):
    """Het contract: dit stuur je op (les 7, slide 15)."""

    thuisploeg: str = Field(examples=["Club Brugge"])
    uitploeg: str = Field(examples=["Gent"])
    # De odds zijn optioneel. Het model heeft ze niet nodig (geen feature, keuze uit deel 2).
    # Alleen om te beslissen of het een tip is, moet je ze meegeven: alle drie of geen.
    odds_thuis: float | None = Field(default=None, gt=1, le=100, examples=[1.6])
    odds_gelijk: float | None = Field(default=None, gt=1, le=100, examples=[4.0])
    odds_uit: float | None = Field(default=None, gt=1, le=100, examples=[5.0])

    def heeft_odds(self) -> bool:
        return self.odds_thuis is not None

    @field_validator("thuisploeg", "uitploeg")
    @classmethod
    def bekende_ploeg(cls, ploeg: str) -> str:
        if ploeg not in PLOEGEN:
            raise ValueError(f"onbekende ploeg, kies uit: {', '.join(PLOEGEN)}")
        return ploeg

    @model_validator(mode="after")
    def geldige_match(self) -> Self:
        if self.thuisploeg == self.uitploeg:
            raise ValueError("een ploeg kan niet tegen zichzelf spelen")
        aantal_odds = sum(o is not None for o in [self.odds_thuis, self.odds_gelijk, self.odds_uit])
        if aantal_odds == 0:
            return self
        if aantal_odds < 3:
            raise ValueError("geef alle drie de odds mee, of geen enkele")
        # Zelfde regel als in het Pandera-schema: de marge van de bookmaker ligt tussen 0 en 25%.
        marge = 1 / self.odds_thuis + 1 / self.odds_gelijk + 1 / self.odds_uit
        if not 1 <= marge <= 1.25:
            raise ValueError(f"deze odds zijn onmogelijk (1/H + 1/D + 1/A = {marge:.2f})")
        return self


class Voorspelling(BaseModel):
    """Dit krijg je terug."""

    kans_thuiswinst: float
    # Zonder odds blijven deze leeg (null): dan kan je niet zeggen of het een goede gok is.
    kans_bet365: float | None
    verwachte_winst_per_euro: float | None
    tip: bool | None
    up_to_date: bool
    modelversie: str


@app.get("/", include_in_schema=False)
def start() -> RedirectResponse:
    """Wie gewoon de URL opent, komt op de documentatie terecht."""
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "modelversie": VERSIE,
        "ploegen": len(PLOEGEN),
        "laatste_match": DATA["Date"].max().date().isoformat(),
        "up_to_date": is_up_to_date(),
    }


@app.get("/monitoring")
def monitoring() -> dict:
    """Servicemetrieken uit het logboek van deze container, sinds de laatste deploy."""
    return samenvatting(lees_logboek(CFG["log"]["pad"]))


# Twee voorbeelden in /docs: kies ze in het keuzemenu bij "Examples".
VOORBEELDEN = {
    "zonder_odds": {
        "summary": "Alleen de kans (zonder odds)",
        "value": {"thuisploeg": "Anderlecht", "uitploeg": "Standard"},
    },
    "met_odds": {
        "summary": "Kans + tip (met de odds van Bet365)",
        "value": {
            "thuisploeg": "Club Brugge",
            "uitploeg": "Gent",
            "odds_thuis": 1.6,
            "odds_gelijk": 4.0,
            "odds_uit": 5.0,
        },
    },
}


@app.post("/predict")
def predict(wedstrijd: Annotated[Wedstrijd, Body(openapi_examples=VOORBEELDEN)]) -> Voorspelling:
    start = time.perf_counter()
    # Zelfde features als bij het trainen: vorm thuisploeg min vorm uitploeg.
    verschil = VORM.loc[wedstrijd.thuisploeg] - VORM.loc[wedstrijd.uitploeg]
    rij = pd.DataFrame([verschil.to_numpy()], columns=[f"verschil_{k}" for k in VORMKOLOMMEN])
    kans = float(MODEL.predict_proba(rij[alle_features(CFG)])[0, 1])

    vers = is_up_to_date()
    kans_bet365 = winst = tip = None
    if wedstrijd.heeft_odds():
        ruw = [1 / wedstrijd.odds_thuis, 1 / wedstrijd.odds_gelijk, 1 / wedstrijd.odds_uit]
        kans_bet365 = round(ruw[0] / sum(ruw), 3)
        winst = round(kans * wedstrijd.odds_thuis - 1, 3)
        # Vangrail: oude data, dan nooit een tip. De kans tonen we wel.
        tip = vers and winst > CFG["winst"]["drempel"]
    antwoord = Voorspelling(
        kans_thuiswinst=round(kans, 3),
        kans_bet365=kans_bet365,
        verwachte_winst_per_euro=winst,
        tip=tip,
        up_to_date=vers,
        modelversie=VERSIE,
    )
    schrijf_log(
        status=200,
        input=wedstrijd.model_dump(),
        kans=antwoord.kans_thuiswinst,
        tip=antwoord.tip,
        up_to_date=vers,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        modelversie=VERSIE,
    )
    return antwoord
