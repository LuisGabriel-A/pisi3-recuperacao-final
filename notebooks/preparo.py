"""Leitura dos dados do INMET, usada por todas as etapas depois da EDA inicial."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

LIMITE_MM = 5  # chuva relevante: 5 mm ou mais somados nas próximas 3 horas
ARQUIVO = Path(__file__).parent.parent / "dados" / "inmet_a301_recife_2018_2021.csv"
NOMES = {"chuva_mm": "Chuva", "chuva_3h": "Chuva em 3h", "chuva_6h": "Chuva em 6h", "pressao": "Pressão", "temp": "Temperatura",
         "orvalho": "Ponto de orvalho", "umidade": "Umidade", "vento_vel": "Vento", "rajada": "Rajada", "umidade_var_3h": "Mudança da umidade em 3h",
         "temp_var_3h": "Mudança da temperatura em 3h", "pressao_var_3h": "Mudança da pressão em 3h", "mês": "Mês", "hora do dia": "Hora do dia"}
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
COLUNAS = ["datetime", "chuva_mm", "pressao", "pressao_max", "pressao_min", "temp", "orvalho",
           "temp_max", "temp_min", "orvalho_max", "orvalho_min", "umidade_max", "umidade_min",
           "umidade", "vento_dir", "rajada", "vento_vel", "estacao"]


def carregar():
    df = pd.read_csv(ARQUIVO, header=0, names=COLUNAS, parse_dates=["datetime"])
    df["datetime"] -= pd.Timedelta(hours=3)  # o INMET registra em UTC, Recife é UTC-3
    df["mes"] = df.datetime.dt.month
    df["hora"] = df.datetime.dt.hour
    return df.drop(columns="estacao")


def salvar(fig, nome):
    """Troca o ponto por vírgula nos números da figura e guarda em figuras/."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    fig.canvas.draw()
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if isinstance(eixo.get_major_formatter(), ScalarFormatter):
                eixo.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        for texto in [ax.title, *ax.texts]:
            texto.set_text(re.sub(r"(?<=\d)\.(?=\d)", ",", texto.get_text()))
    fig.savefig(ARQUIVO.parent.parent / "figuras" / f"{nome}.png", dpi=200, bbox_inches="tight")


def criar_variaveis(d):
    """Recebe as horas de uma estação. Devolve X (o que se sabe na hora t) e y (se chove 5 mm ou mais nas 3 horas seguintes)."""
    d = d.set_index("datetime").asfreq("h")  # as horas que faltam viram linhas vazias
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


def montar_previsao():
    """Dados de previsão do Recife."""
    return criar_variaveis(carregar())


def montar_capitais():
    """Dados de previsão das 27 capitais, em ordem de tempo. Devolve X, y e o grupo (capital e região) de cada hora."""
    d = pd.read_csv(ARQUIVO.parent / "inmet_capitais_2018_2021.csv.gz", parse_dates=["datetime"])
    partes = []
    for (capital, regiao), g in d.groupby(["capital", "regiao"]):
        X, y = criar_variaveis(g)
        # a pressão muda com a altitude, por isso vira a diferença para a média da própria estação (sem olhar 2021)
        X["pressao"] -= X.pressao[X.index.year <= 2020].mean()
        partes.append(X.assign(chuva_relevante=y, capital=capital, regiao=regiao))
    t = pd.concat(partes).sort_index(kind="stable")
    return t.drop(columns=["chuva_relevante", "capital", "regiao"]), t.chuva_relevante, t[["capital", "regiao"]]
