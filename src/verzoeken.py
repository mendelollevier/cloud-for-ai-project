"""Verzoeken sturen naar de API, om het logboek te vullen en drift te testen.

python -m src.verzoeken http://127.0.0.1:8000
python -m src.verzoeken https://thuiswinst-api.onrender.com --verschuif

Gewone verzoeken: echte matchen van dit seizoen, met hun echte Bet365-odds.
--verschuif: dezelfde matchen, maar het thuisvoordeel is verdwenen (zoals in 2020, toen er
zonder publiek gespeeld werd): de bookmaker geeft de thuisploeg 25% minder kans.
"""

import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from .config import laad_config
from .data import laad_seizoenen


def odds_zonder_thuisvoordeel(h: float, d: float, a: float) -> tuple[float, float, float]:
    """25% van de kans op thuiswinst gaat naar de uitploeg. De marge blijft dezelfde."""
    marge = 1 / h + 1 / d + 1 / a
    kh, kd, ka = (1 / h) / marge, (1 / d) / marge, (1 / a) / marge
    kh, ka = kh * 0.75, ka + kh * 0.25
    return tuple(round(1 / (k * marge), 2) for k in (kh, kd, ka))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--aantal", type=int, default=200)
    parser.add_argument("--verschuif", action="store_true")
    args = parser.parse_args()

    cfg = laad_config()
    data = laad_seizoenen(cfg["data"]["pad"])
    matchen = data[data["seizoen"] == cfg["split"]["live"]].dropna(subset=["B365H"])
    gekozen = matchen.sample(args.aantal, replace=True, random_state=42)

    tijden = []
    for _, m in gekozen.iterrows():
        odds = (m["B365H"], m["B365D"], m["B365A"])
        if args.verschuif:
            odds = odds_zonder_thuisvoordeel(*odds)
        body = {
            "thuisploeg": m["HomeTeam"],
            "uitploeg": m["AwayTeam"],
            "odds_thuis": float(odds[0]),
            "odds_gelijk": float(odds[1]),
            "odds_uit": float(odds[2]),
        }
        verzoek = Request(
            f"{args.url}/predict",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with urlopen(verzoek, timeout=120) as antwoord:
                antwoord.read()
        except HTTPError as fout:
            print(f"{fout.code}: {body}")
        tijden.append((time.perf_counter() - start) * 1000)

    # De latency zoals de gebruiker ze voelt: met netwerk en eventueel het wakker worden.
    t = np.array(tijden)
    print(f"{len(t)} verzoeken naar {args.url}")
    print(f"latency bij de client: mediaan {np.median(t):.0f} ms")
    print(f"latency bij de client: p95 {np.percentile(t, 95):.0f} ms")
    print(f"eerste verzoek: {t[0]:.0f} ms")


if __name__ == "__main__":
    main()
