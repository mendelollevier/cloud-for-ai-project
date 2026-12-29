"""Test dat we gepromoveerde ploegen juist herkennen."""

import pandas as pd

from src.gepromoveerd import gepromoveerde_ploegen, met_gepromoveerde


def test_nieuwe_ploeg_is_gepromoveerd():
    df = pd.DataFrame(
        {
            "seizoen": ["24-25", "24-25", "25-26", "25-26"],
            "HomeTeam": ["Gent", "Genk", "Gent", "Beveren"],
            "AwayTeam": ["Genk", "Gent", "Beveren", "Gent"],
        }
    )
    nieuw = gepromoveerde_ploegen(df)
    assert nieuw == {"25-26": {"Beveren"}}
    assert met_gepromoveerde(df, nieuw).tolist() == [False, False, True, True]
