"""Haal het lopende seizoen opnieuw op van football-data.co.uk."""

from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

MAP = Path("data/seizoenen")


def seizoen(vandaag: date) -> tuple[str, str]:
    """Geef de code voor de link (bv. "2627") en de bestandsnaam (bv. "26-27").

    Een seizoen begint eind juli: vanaf juli tellen we dus het nieuwe seizoen.
    """
    start = vandaag.year if vandaag.month >= 7 else vandaag.year - 1
    a, b = start % 100, (start + 1) % 100
    return f"{a:02d}{b:02d}", f"{a:02d}-{b:02d}"


def ververs(vandaag: date | None = None) -> None:
    code, naam = seizoen(vandaag or date.today())
    url = f"https://www.football-data.co.uk/mmz4281/{code}/B1.csv"
    try:
        with urlopen(url, timeout=30) as antwoord:
            inhoud = antwoord.read()
    except HTTPError as fout:
        # Begin juli staat het nieuwe bestand er soms nog niet: dan gewoon niets doen.
        if fout.code == 404:
            print(f"Seizoen {naam} staat nog niet online, niets gedaan.")
            return
        raise
    # Veiligheid: een echt B1-bestand begint met de kolom "Div".
    if b"Div" not in inhoud[:10]:
        raise ValueError("Download is geen B1-bestand, niets overschreven.")
    doel = MAP / f"{naam}.csv"
    doel.write_bytes(inhoud)
    aantal = inhoud.count(b"\n") - 1
    print(f"{doel} bijgewerkt: {aantal} matchen")


if __name__ == "__main__":
    ververs()