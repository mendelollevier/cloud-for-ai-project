"""Gepromoveerde ploegen apart evalueren, zoals beloofd in deel 1.

python -m src.gepromoveerd

Een gepromoveerde ploeg speelde vorig seizoen niet in de Pro League. Haar vorm komt dus
uit vorige seizoenen of uit weinig matchen, en dan is de voorspelling misschien slechter.
We vergelijken op validatie (24-25) en test (25-26): matchen mét en zonder zo'n ploeg.
"""

import pandas as pd
from sklearn.metrics import log_loss

from .config import laad_config
from .predict import voorspel
from .train import kans_bet365, laad_en_maak_features, splits, train
from .winst import winst


def gepromoveerde_ploegen(df: pd.DataFrame) -> dict[str, set[str]]:
    """Per seizoen: de ploegen die het seizoen ervoor niet meespeelden."""
    seizoenen = sorted(df["seizoen"].unique())
    ploegen = {s: set(df.loc[df["seizoen"] == s, "HomeTeam"]) for s in seizoenen}
    paren = zip(seizoenen[:-1], seizoenen[1:], strict=True)  # (vorig seizoen, dit seizoen)
    return {nu: ploegen[nu] - ploegen[vorig] for vorig, nu in paren}


def met_gepromoveerde(deel: pd.DataFrame, nieuw: dict[str, set[str]]) -> pd.Series:
    """True als de thuis- of uitploeg dit seizoen gepromoveerd is."""
    return deel.apply(
        lambda m: (
            m["HomeTeam"] in nieuw.get(m["seizoen"], set())
            or m["AwayTeam"] in nieuw.get(m["seizoen"], set())
        ),
        axis=1,
    )


def evalueer_groep(model, groep: pd.DataFrame, cfg: dict) -> dict:
    y = groep[cfg["doel"]]
    kans = voorspel(model, groep, cfg)
    w = winst(groep, kans, cfg["winst"]["drempel"], cfg["winst"]["inzet"])
    return {
        "matchen": len(groep),
        "log_loss_model": round(log_loss(y, kans, labels=[0, 1]), 3),
        "log_loss_bet365": round(log_loss(y, kans_bet365(groep), labels=[0, 1]), 3),
        "tips": w["tips"],
        "winst_euro": w["winst"],
    }


def main() -> None:
    cfg = laad_config()
    df = laad_en_maak_features(cfg)
    model, _, _ = train(df, cfg)
    _, validatie, test = splits(df, cfg)
    nieuw = gepromoveerde_ploegen(df)

    rijen = []
    for naam, deel in [("validatie", validatie), ("test", test)]:
        deel = deel.dropna(subset=["B365H", "B365D", "B365A"])
        seizoen = deel["seizoen"].iloc[0]
        print(f"Gepromoveerd in {seizoen}: {', '.join(sorted(nieuw[seizoen]))}")
        mask = met_gepromoveerde(deel, nieuw)
        for groep, rijen_groep in [("met gepromoveerde", deel[mask]), ("zonder", deel[~mask])]:
            rijen.append({"deel": naam, "groep": groep, **evalueer_groep(model, rijen_groep, cfg)})
    print()
    print(pd.DataFrame(rijen).to_string(index=False))


if __name__ == "__main__":
    main()
