"""Junta uma estação automática do INMET de cada capital do Brasil em um arquivo só.

Baixe 2018.zip a 2021.zip em https://portal.inmet.gov.br/dadoshistoricos e rode:
    python dados/preparar_capitais.py PASTA_DOS_ZIPS
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# código da estação, capital e diferença do horário local para o UTC
CAPITAIS = {
    "Norte": [("A104", "Rio Branco", -5), ("A101", "Manaus", -4), ("A249", "Macapá", -3), ("A201", "Belém", -3),
              ("A925", "Porto Velho", -4), ("A135", "Boa Vista", -4), ("A009", "Palmas", -3)],
    "Nordeste": [("A303", "Maceió", -3), ("A401", "Salvador", -3), ("A305", "Fortaleza", -3), ("A203", "São Luís", -3),
                 ("A320", "João Pessoa", -3), ("A301", "Recife", -3), ("A312", "Teresina", -3), ("A304", "Natal", -3),
                 ("A409", "Aracaju", -3)],
    "Centro-Oeste": [("A001", "Brasília", -3), ("A002", "Goiânia", -3), ("A702", "Campo Grande", -4), ("A901", "Cuiabá", -4)],
    "Sudeste": [("A612", "Vitória", -3), ("F501", "Belo Horizonte", -3), ("A636", "Rio de Janeiro", -3), ("A701", "São Paulo", -3)],
    "Sul": [("A807", "Curitiba", -3), ("A806", "Florianópolis", -3), ("A801", "Porto Alegre", -3)],
}
ESTACOES = {codigo: (regiao, capital, fuso) for regiao, lista in CAPITAIS.items() for codigo, capital, fuso in lista}
# posição de cada medição no arquivo do INMET (a ordem é a mesma em todos os anos)
COLUNAS = {2: "chuva_mm", 3: "pressao", 7: "temp", 8: "orvalho", 15: "umidade"}


def ler(arquivo, codigo):
    regiao, capital, fuso = ESTACOES[codigo]
    t = pd.read_csv(arquivo, sep=";", decimal=",", encoding="latin1", skiprows=8, na_values=["-9999", "-9999,0"])
    dia = t.iloc[:, 0].astype(str).str.replace("/", "-")
    hora = t.iloc[:, 1].astype(str).str[:2]
    d = t.iloc[:, list(COLUNAS)].set_axis(list(COLUNAS.values()), axis=1).apply(pd.to_numeric)
    d.insert(0, "datetime", pd.to_datetime(dia + " " + hora, format="%Y-%m-%d %H") + pd.Timedelta(hours=fuso))
    d.insert(1, "capital", capital)
    d.insert(2, "regiao", regiao)
    # valores impossíveis viram vazios
    umidos = ["temp", "orvalho", "umidade"]
    if capital == "Belém":  # o sensor falhou em 10 e 11/03/2020 e chegou a marcar -5 °C
        d.loc[d.datetime.between("2020-03-10 11:00", "2020-03-11 10:00"), umidos] = np.nan
    d.loc[d.orvalho > d.temp + 0.2, umidos] = np.nan  # o ponto de orvalho não pode passar da temperatura
    # o ano só entra se a estação mediu tudo em pelo menos metade das horas
    return d if d.notna().all(axis=1).mean() >= 0.5 else d.iloc[:0]


if __name__ == "__main__":
    partes = []
    for ano in range(2018, 2022):
        with zipfile.ZipFile(Path(sys.argv[1]) / f"{ano}.zip") as z:
            for nome in z.namelist():
                codigo = (nome.split("/")[-1].split("_") + [""] * 4)[3]
                if codigo in ESTACOES:
                    with z.open(nome) as f:
                        partes.append(ler(f, codigo))
    d = pd.concat(partes).dropna(subset=list(COLUNAS.values()), how="all").sort_values(["capital", "datetime"])
    assert not d.duplicated(["capital", "datetime"]).any()
    d.to_csv(Path(__file__).parent / "inmet_capitais_2018_2021.csv.gz", index=False)
    print(f"{len(d)} horas de {d.capital.nunique()} capitais")
