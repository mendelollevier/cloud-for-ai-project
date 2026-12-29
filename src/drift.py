"""Driftdetector: verschilt wat de API nu binnenkrijgt van waarop het model getraind is?

python -m src.drift                        # de laatste 200 verzoeken op deze machine
python -m src.drift pad/naar/logboek.jsonl

We meten de PSI (les 10, slide 15) op twee dingen:
- input: de kans op thuiswinst volgens de odds van Bet365 (1/odds, zonder marge)
- output: de kans die ons model geeft
"""

import json
import sys

import numpy as np

from .config import alle_features, laad_config
from .monitor import lees_logboek
from .train import kans_bet365, laad_en_maak_features

# PSI onder 0,1: niets aan de hand. 0,1 tot 0,25: in de gaten houden. Boven 0,25: alarm.
DREMPEL = 0.25
# We kijken naar een venster: de laatste 200 verzoeken. Over het hele logboek zou een
# verschuiving van vandaag verdrinken in maanden gewoon verkeer.
VENSTER = 200


def psi(referentie: np.ndarray, huidig: np.ndarray, bakjes: int = 10) -> float:
    """PSI = som over de bakjes van (huidig - referentie) x ln(huidig / referentie).

    De bakjes zijn de decielen van de referentie: in elk bakje zit 10% van de referentie.
    """
    grenzen = np.quantile(referentie, np.linspace(0, 1, bakjes + 1))
    grenzen[0], grenzen[-1] = -np.inf, np.inf
    ref = np.histogram(referentie, grenzen)[0] / len(referentie)
    nu = np.histogram(huidig, grenzen)[0] / len(huidig)
    # Een leeg bakje zou ln(0) geven: een heel klein getal in de plaats.
    ref, nu = np.clip(ref, 1e-4, None), np.clip(nu, 1e-4, None)
    return float(np.sum((nu - ref) * np.log(nu / ref)))


def referentie() -> tuple[np.ndarray, np.ndarray]:
    """Wat het model zag bij het trainen en valideren: seizoenen 21-22 tot en met 24-25."""
    import joblib

    cfg = laad_config()
    df = laad_en_maak_features(cfg)
    s = cfg["split"]
    ref = df[df["seizoen"].isin([*s["train"], s["validatie"]])].dropna(subset=["B365H"])
    model = joblib.load(cfg["model"]["pad"])
    kans_model = model.predict_proba(ref[alle_features(cfg)])[:, 1]
    return kans_bet365(ref).to_numpy(), kans_model


def kans_uit_odds(invoer: dict) -> float:
    ruw = [1 / invoer["odds_thuis"], 1 / invoer["odds_gelijk"], 1 / invoer["odds_uit"]]
    return ruw[0] / sum(ruw)


def main() -> None:
    pad = sys.argv[1] if len(sys.argv) > 1 else laad_config()["log"]["pad"]
    goed = [r for r in lees_logboek(pad) if r.get("status") == 200][-VENSTER:]
    ref_input, ref_output = referentie()
    # De input-drift kan alleen op verzoeken mét odds.
    nu_input = np.array(
        [kans_uit_odds(r["input"]) for r in goed if r["input"].get("odds_thuis") is not None]
    )
    nu_output = np.array([r["kans"] for r in goed])

    resultaat = {"verzoeken": len(goed), "drempel": DREMPEL}
    for naam, ref, nu in [("input", ref_input, nu_input), ("output", ref_output, nu_output)]:
        if len(nu) == 0:
            resultaat[f"psi_{naam}"] = None  # geen verzoeken om op te meten
            continue
        waarde = psi(ref, nu)
        resultaat[f"psi_{naam}"] = round(waarde, 3)
        resultaat[f"alarm_{naam}"] = waarde > DREMPEL
    print(json.dumps(resultaat, indent=2))


if __name__ == "__main__":
    main()
