"""Leitura dos dados do INMET, usada por todas as etapas depois da EDA inicial."""
from pathlib import Path

import pandas as pd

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
