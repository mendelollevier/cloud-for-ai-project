"""Tests op het endpoint: het contract houdt, en een fout geeft een nette 422."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.api import app
from src.features import VORMKOLOMMEN, maak_features, vorm_nu

client = TestClient(app)
GOED = {
    "thuisploeg": "Club Brugge",
    "uitploeg": "Gent",
    "odds_thuis": 1.6,
    "odds_gelijk": 4.0,
    "odds_uit": 5.0,
}


def test_health():
    assert client.get("/health").status_code == 200


def test_geldige_wedstrijd_geeft_een_kans():
    antwoord = client.post("/predict", json=GOED)
    assert antwoord.status_code == 200
    assert 0 < antwoord.json()["kans_thuiswinst"] < 1


@pytest.mark.parametrize(
    "fout",
    [
        {"thuisploeg": "Barcelona"},  # onbekende ploeg
        {"uitploeg": "Club Brugge"},  # tegen zichzelf
        {"odds_thuis": 0.5},  # odds onder 1
        {"odds_thuis": 2, "odds_gelijk": 2, "odds_uit": 2},  # onmogelijke marge
        {"odds_thuis": "veel"},  # geen getal
    ],
)
def test_ongeldige_wedstrijd_geeft_422(fout):
    assert client.post("/predict", json={**GOED, **fout}).status_code == 422


def test_vorm_nu_is_dezelfde_als_bij_het_trainen(ruw):
    """De API rekent de vorm anders uit dan maak_features. Het moet wel hetzelfde getal geven."""
    laatste = ruw.dropna(subset=["FTR"]).index[-1]
    ploeg = ruw.loc[laatste, "HomeTeam"]
    bij_trainen = maak_features(ruw).loc[laatste]
    in_api = vorm_nu(ruw.drop(index=laatste))
    thuis = in_api.loc[ploeg]
    uit = in_api.loc[ruw.loc[laatste, "AwayTeam"]]
    verwacht = [bij_trainen[f"verschil_{k}"] for k in VORMKOLOMMEN]
    assert np.allclose((thuis - uit).to_numpy(), verwacht, equal_nan=True)


def test_elke_voorspelling_komt_in_het_logboek(cfg):
    voor = cfg["log"]["pad"].read_text(encoding="utf-8").count("\n")
    client.post("/predict", json=GOED)
    regels = cfg["log"]["pad"].read_text(encoding="utf-8").splitlines()
    assert len(regels) == voor + 1
    laatste = json.loads(regels[-1])
    for veld in ["input", "kans", "latency_ms", "modelversie"]:
        assert veld in laatste


def test_oude_data_geeft_nooit_een_tip(monkeypatch):
    """De vangrail: is de data niet up-to-date, dan staat tip altijd op False."""
    monkeypatch.setattr(api, "is_up_to_date", lambda: False)
    antwoord = client.post("/predict", json=GOED).json()
    assert antwoord["up_to_date"] is False
    assert antwoord["tip"] is False


def test_zonder_odds_geeft_wel_een_kans_maar_geen_tip():
    antwoord = client.post("/predict", json={"thuisploeg": "Anderlecht", "uitploeg": "Standard"})
    assert antwoord.status_code == 200
    assert 0 < antwoord.json()["kans_thuiswinst"] < 1
    assert antwoord.json()["tip"] is None


def test_maar_een_deel_van_de_odds_geeft_422():
    verzoek = {"thuisploeg": "Anderlecht", "uitploeg": "Standard", "odds_thuis": 2.0}
    assert client.post("/predict", json=verzoek).status_code == 422
