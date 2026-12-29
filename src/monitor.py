"""Servicemetrieken en modelmetrieken uit het logboek (les 10, slide 7-10).

python -m src.monitor                       # het logboek van deze machine
python -m src.monitor pad/naar/logboek.jsonl
"""

import json
import sys
from pathlib import Path

import numpy as np

from .config import laad_config

BAKJES = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"]


def lees_logboek(pad: str | Path) -> list[dict]:
    """Elke regel is één JSON-object. Regels die geen JSON zijn (bv. van uvicorn) slaan we over."""
    regels = []
    for regel in Path(pad).read_text(encoding="utf-8").splitlines():
        try:
            regels.append(json.loads(regel))
        except json.JSONDecodeError:
            continue
    return regels


def samenvatting(regels: list[dict]) -> dict:
    """Wat er in het logboek staat, in een paar getallen."""
    goed = [r for r in regels if r.get("status") == 200]
    geweigerd = [r for r in regels if r.get("status") == 422]
    if not goed:
        return {"voorspellingen": 0, "geweigerd_422": len(geweigerd)}
    latency = np.array([r["latency_ms"] for r in goed])
    kansen = np.array([r["kans"] for r in goed])
    met_odds = [r for r in goed if r.get("tip") is not None]
    verdeling, _ = np.histogram(kansen, bins=[0, 0.2, 0.4, 0.6, 0.8, 1])
    return {
        # Servicemetrieken
        "voorspellingen": len(goed),
        "geweigerd_422": len(geweigerd),
        "latency_mediaan_ms": round(float(np.median(latency)), 2),
        "latency_p95_ms": round(float(np.percentile(latency, 95)), 2),
        # Softwaremetriek uit deel 1: % voorspellingen met up-to-date data (doel 100%)
        "up_to_date_pct": round(100 * np.mean([r["up_to_date"] for r in goed]), 1),
        # Modelmetrieken: hoe de voorspellingen verdeeld zijn
        "kans_gemiddeld": round(float(kansen.mean()), 3),
        "kans_verdeling": dict(zip(BAKJES, verdeling.tolist(), strict=True)),
        # Tips tellen we alleen bij verzoeken mét odds: zonder odds kan er geen tip zijn.
        "met_odds": len(met_odds),
        "tips_pct": round(100 * np.mean([r["tip"] for r in met_odds]), 1) if met_odds else None,
        "modelversies": sorted({r["modelversie"] for r in goed}),
    }


def main() -> None:
    pad = sys.argv[1] if len(sys.argv) > 1 else laad_config()["log"]["pad"]
    print(json.dumps(samenvatting(lees_logboek(pad)), indent=2))


if __name__ == "__main__":
    main()
