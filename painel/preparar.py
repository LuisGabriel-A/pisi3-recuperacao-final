"""Treina de novo os modelos escolhidos nos notebooks 03 e 04 e salva tudo o que o painel usa.

O painel só lê os arquivos desta pasta, ele não treina nada. Para refazer: python painel/preparar.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, silhouette_samples, silhouette_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent / "notebooks"))
from preparo import carregar, montar_capitais, montar_previsao

SAIDA = Path(__file__).parent / "dados"
SEMENTE, AMOSTRA = 42, 10_000


def salvar(tabela, nome):
    tabela.to_csv(SAIDA / f"{nome}.csv.gz", index=False)


def clusterizacao():
    """Mesmos passos do notebook 02: padronizar, PCA com 3 componentes, K-Means de 2 a 20 e HDBSCAN."""
    ordem = [f"{v}{s}" for v in ["pressao", "temp", "orvalho", "umidade"] for s in ["", "_max", "_min"]]
    d = carregar().dropna(subset=ordem + ["chuva_mm"]).reset_index(drop=True)
    Z = PCA(3).fit_transform(StandardScaler().fit_transform(d[ordem]))
    amostra = np.random.default_rng(SEMENTE).choice(len(Z), AMOSTRA, replace=False)
    saida = d[["datetime", "chuva_mm", "temp", "umidade", "orvalho", "pressao"]].assign(pc1=Z[:, 0].round(3), pc2=Z[:, 1].round(3))
    escolha, silhuetas = [], []
    for k in range(2, 21):
        m = KMeans(k, n_init=10, random_state=SEMENTE).fit(Z)
        novo = d.temp.groupby(m.labels_).mean().rank().astype(int)  # grupos numerados do mais frio ao mais quente
        saida[f"k{k}"] = novo.loc[m.labels_].to_numpy()
        escolha.append({"k": k, "inercia": m.inertia_, "silhueta": silhouette_score(Z, m.labels_, sample_size=AMOSTRA, random_state=SEMENTE)})
        s = silhouette_samples(Z[amostra], m.labels_[amostra])
        silhuetas.append(pd.DataFrame({"k": k, "grupo": saida[f"k{k}"].to_numpy()[amostra], "silhueta": s.round(3)}).iloc[:3000])
    h = HDBSCAN(min_cluster_size=200, min_samples=25, copy=True).fit_predict(Z)
    saida["hdbscan"] = h + 1  # 0 é ruído
    salvar(saida, "grupos"); salvar(pd.DataFrame(escolha).round(4), "escolha_k"); salvar(pd.concat(silhuetas), "silhuetas")


def limiar_f2(real, prob):
    p, r, t = precision_recall_curve(real, prob)
    return float(t[(5 * p * r / (4 * p + r + 1e-9))[:-1].argmax()])


def validar(modelo, X, y, rodadas):
    """Previsões das horas de validação, que servem para escolher o limiar sem olhar 2021."""
    fora = np.full(len(X), np.nan)
    for i, j in rodadas:
        fora[j] = clone(modelo).fit(X.iloc[i], y.iloc[i]).predict_proba(X.iloc[j])[:, 1]
    return fora


def por_grupo(fora, real, grupo, limiar):
    """Um limiar para cada grupo, para que todos cheguem ao mesmo recall na validação."""
    chuva = (real == 1) & ~np.isnan(fora)
    alvo = (fora[chuva] >= limiar).mean()
    return {g: float(np.quantile(fora[chuva & (grupo == g)], 1 - alvo)) for g in pd.unique(grupo)}


def estacao_do_ano(indice):
    return np.where(indice.month.isin(range(4, 9)), "Chuvosa", "Seca")


def logistica():
    return Pipeline([("escala", StandardScaler()), ("modelo", LogisticRegression(C=0.01, max_iter=2000))])


def recife():
    X, y = montar_previsao()
    tr, te = X.index.year <= 2020, X.index.year == 2021
    modelos = {"Regressão Logística": logistica(),
               "Random Forest": RandomForestClassifier(300, max_depth=12, min_samples_leaf=100, random_state=SEMENTE, n_jobs=-1)}
    rodadas = list(TimeSeriesSplit(5, gap=6).split(X[tr]))
    teste, limiares, metricas, real = X[te].assign(real=y[te]), {}, {}, y[tr].to_numpy()
    for nome, m in modelos.items():
        fora = validar(m, X[tr], y[tr], rodadas)
        ok = ~np.isnan(fora)
        lim = limiar_f2(real[ok], fora[ok])
        limiares[nome] = {"único": lim, **por_grupo(fora, real, estacao_do_ano(X[tr].index), lim)}
        teste[nome] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        metricas[nome] = {"treino": average_precision_score(y[tr], m.predict_proba(X[tr])[:, 1]), "teste": average_precision_score(y[te], teste[nome]),
                          "validação": float(np.mean([average_precision_score(real[j], fora[j]) for _, j in rodadas]))}
    (SAIDA / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=1), encoding="utf-8")
    modelos["Random Forest"].n_jobs = 1
    lr, rf = modelos.values()
    joblib.dump({"modelos": modelos, "colunas": list(X.columns)}, SAIDA / "modelos_recife.joblib", compress=3)
    salvar(teste.reset_index(), "teste_recife")
    # participação de cada variável na previsão, como no notebook 03
    amostra = X[te].sample(2000, random_state=SEMENTE).sort_index()
    valores = {"Regressão Logística": lr["modelo"].coef_[0] * lr["escala"].transform(amostra), "Random Forest": shap.TreeExplainer(rf)(amostra).values[:, :, 1]}
    familia = lambda c: {"hora_sen": "hora do dia", "hora_cos": "hora do dia", "mes_sen": "mês", "mes_cos": "mês"}.get(c, c)
    partes = pd.DataFrame({n: pd.DataFrame(v, columns=X.columns).T.groupby(familia).sum().abs().mean(axis=1) for n, v in valores.items()})
    salvar((partes / partes.sum() * 100).round(2).rename_axis("variavel").reset_index(), "shap_global")
    return limiares


def capitais():
    X, y, grupo = montar_capitais()
    tr, te = X.index.year <= 2020, X.index.year == 2021
    modelos = {"Regressão Logística": logistica(),
               "Random Forest": RandomForestClassifier(200, max_depth=16, min_samples_leaf=50, max_samples=0.3, random_state=SEMENTE, n_jobs=-1)}
    horas = X[tr].index.unique()
    rodadas = [(np.flatnonzero(X[tr].index <= horas[i[-1]]), np.flatnonzero((X[tr].index >= horas[j[0]]) & (X[tr].index <= horas[j[-1]])))
               for i, j in TimeSeriesSplit(5, gap=6).split(horas)]
    teste, limiares, real = grupo[te].assign(real=y[te]), {}, y[tr].to_numpy()
    for nome, m in modelos.items():
        fora = validar(m, X[tr], y[tr], rodadas)
        ok = ~np.isnan(fora)
        lim = limiar_f2(real[ok], fora[ok])
        limiares[nome] = {"único": lim, **por_grupo(fora, real, grupo.regiao[tr].to_numpy(), lim)}
        teste[nome] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1].round(5)
    salvar(teste.reset_index(), "teste_capitais")
    return limiares


if __name__ == "__main__":
    SAIDA.mkdir(exist_ok=True)
    clusterizacao()
    limiares = {"Recife": recife(), "Brasil": capitais()}
    (SAIDA / "limiares.json").write_text(json.dumps(limiares, ensure_ascii=False, indent=1), encoding="utf-8")
    for base, modelo in limiares.items():
        for nome, lim in modelo.items():
            print(base, nome, {g: round(v, 3) for g, v in lim.items()})
