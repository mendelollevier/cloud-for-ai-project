"""Tests op de monitoring: de samenvatting van het logboek en de driftdetector."""

import numpy as np

from src.drift import DREMPEL, psi
from src.monitor import samenvatting
from src.verzoeken import odds_zonder_thuisvoordeel


def test_samenvatting_telt_juist():
    regels = [
        {"status": 200, "latency_ms": 2, "kans": 0.3, "tip": False, "up_to_date": True,
         "modelversie": "a"},
        {"status": 200, "latency_ms": 4, "kans": 0.7, "tip": True, "up_to_date": False,
         "modelversie": "a"},
        {"status": 422, "fouten": ["onbekende ploeg"], "modelversie": "a"},
    ]  # fmt: skip
    s = samenvatting(regels)
    assert s["voorspellingen"] == 2
    assert s["geweigerd_422"] == 1
    assert s["latency_mediaan_ms"] == 3
    assert s["up_to_date_pct"] == 50


def test_psi_zelfde_verdeling_geeft_geen_alarm():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=2000), rng.normal(size=2000)) < 0.1


def test_psi_verschoven_verdeling_geeft_alarm():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=2000), rng.normal(loc=1, size=2000)) > DREMPEL


def test_verschuiving_houdt_de_marge():
    h, d, a = odds_zonder_thuisvoordeel(2.0, 3.5, 3.6)
    assert h > 2.0  # thuisploeg minder kans, dus hogere odds
    assert abs((1 / h + 1 / d + 1 / a) - (1 / 2.0 + 1 / 3.5 + 1 / 3.6)) < 0.01
