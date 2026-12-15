"""Leitura dos dados do INMET, usada por todas as etapas depois da EDA inicial."""
from pathlib import Path

import numpy as np
import pandas as pd

LIMITE_MM = 5  # chuva relevante: 5 mm ou mais somados nas próximas 3 horas
ARQUIVO = Path(__file__).parent.parent / "dados" / "inmet_a301_recife_2018_2021.csv"
COLUNAS = ["datetime", "chuva_mm", "pressao", "pressao_max", "pressao_min", "temp", "orvalho",
           "temp_max", "temp_min", "orvalho_max", "orvalho_min", "umidade_max", "umidade_min",
           "umidade", "vento_dir", "rajada", "vento_vel", "estacao"]


def carregar():
    df = pd.read_csv(ARQUIVO, header=0, names=COLUNAS, parse_dates=["datetime"])
    df["datetime"] -= pd.Timedelta(hours=3)  # o INMET registra em UTC, Recife é UTC-3
    df["mes"] = df.datetime.dt.month
    df["hora"] = df.datetime.dt.hour
    return df.drop(columns="estacao")


def montar_previsao():
    """Devolve X (o que se sabe na hora t) e y (se chove 5 mm ou mais nas 3 horas seguintes)."""
    d = carregar().set_index("datetime").asfreq("h")  # as horas que faltam viram linhas vazias
    X = d[["pressao", "temp", "orvalho", "umidade", "chuva_mm"]].copy()
    X["chuva_3h"] = d.chuva_mm.rolling(3).sum()
    X["chuva_6h"] = d.chuva_mm.rolling(6).sum()
    for var in ["pressao", "temp", "umidade"]:
        X[f"{var}_var_3h"] = d[var].diff(3)
    # hora e mês em círculo, para que 23h fique perto de 0h e dezembro perto de janeiro
    for nome, valor, total in [("hora", d.index.hour, 24), ("mes", d.index.month, 12)]:
        X[f"{nome}_sen"] = np.sin(2 * np.pi * valor / total)
        X[f"{nome}_cos"] = np.cos(2 * np.pi * valor / total)
    futuro = sum(d.chuva_mm.shift(-i) for i in (1, 2, 3))
    completo = X.notna().all(axis=1) & futuro.notna()
    return X[completo], (futuro[completo] >= LIMITE_MM).astype(int).rename("chuva_relevante")
