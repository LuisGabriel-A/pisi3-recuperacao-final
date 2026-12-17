"""Painel da final de PISI3: chuva no Recife e justiça entre as regiões do Brasil.

Lê os arquivos prontos de painel/dados (veja preparar.py). Para rodar: python painel/app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from dash import Dash, Input, Output, dash_table, dcc, html
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

PASTA = Path(__file__).parent / "dados"


def ler(nome, **opcoes):
    return pd.read_csv(PASTA / f"{nome}.csv.gz", **opcoes)


# ---------- dados ----------
horas = ler("grupos", parse_dates=["datetime"])
horas["ano"], horas["mes"], horas["hora"] = horas.datetime.dt.year, horas.datetime.dt.month, horas.datetime.dt.hour
PONTOS = horas.sample(5000, random_state=42).index
escolha, silhuetas, shap_global = ler("escolha_k"), ler("silhuetas"), ler("shap_global")
recife, brasil = ler("teste_recife", parse_dates=["datetime"]), ler("teste_capitais", parse_dates=["datetime"])
recife["estacao"] = np.where(recife.datetime.dt.month.isin(range(4, 9)), "Chuvosa", "Seca")
recife["periodo"] = pd.cut(recife.datetime.dt.hour, [-1, 5, 11, 17, 23], labels=["Madrugada", "Manhã", "Tarde", "Noite"]).astype(str)
limiares = json.loads((PASTA / "limiares.json").read_text(encoding="utf-8"))
metricas = json.loads((PASTA / "metricas.json").read_text(encoding="utf-8"))
pacote = joblib.load(PASTA / "modelos_recife.joblib")
MODELOS, COLUNAS = pacote["modelos"], pacote["colunas"]
explica_rf = shap.TreeExplainer(MODELOS["Random Forest"])

# ---------- aparência ----------
AZUL, LARANJA, CINZA, TINTA, SUAVE, LINHA = "#257de0", "#f47230", "#c2c2c2", "#161616", "#525252", "#e0e0e0"
COR = {"Regressão Logística": AZUL, "Random Forest": LARANJA}
GRUPOS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
REGIOES = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]
NOMES = {"chuva_mm": "Chuva na última hora", "chuva_3h": "Chuva em 3h", "chuva_6h": "Chuva em 6h", "umidade": "Umidade",
         "orvalho": "Ponto de orvalho", "temp": "Temperatura", "pressao": "Pressão", "umidade_var_3h": "Mudança da umidade",
         "temp_var_3h": "Mudança da temperatura", "pressao_var_3h": "Mudança da pressão", "mês": "Mês", "hora do dia": "Hora do dia"}
DESCRICAO = {1: "Noites frias e úmidas, de junho a setembro", 2: "Noites úmidas, mais comuns de março a maio", 3: "Fim da tarde e noite, de outubro a janeiro",
             4: "Pressão alta e ar mais seco, de julho a setembro", 5: "Manhãs quentes e úmidas, de fevereiro a maio", 6: "Tardes quentes e secas, de outubro a março"}
REGRAS = {"Regra simples": 5, "Regra calibrada": 1.2}  # chuva somada nas últimas 3 horas, em mm
FAMILIA = {"hora_sen": "hora do dia", "hora_cos": "hora do dia", "mes_sen": "mês", "mes_cos": "mês"}


def num(v, casas=0):
    return f"{v:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(v, casas=0):
    return num(v * 100, casas) + "%"


def arrumar(fig, altura=320, legenda=True, **eixos):
    fonte = "IBM Plex Sans, sans-serif"
    fig.update_layout(height=altura, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white", separators=",.",
                      font=dict(family=fonte, size=13, color=SUAVE), showlegend=legenda, hovermode="closest", bargap=0.25,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), hoverlabel=dict(bgcolor=TINTA, font=dict(color="white", family=fonte)))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINHA, automargin=True)
    fig.update_yaxes(gridcolor="#ececec", zeroline=False, automargin=True)
    return fig.update_layout(**eixos)


# ---------- peças da página ----------
def grafico(id_, titulo, nota=None):
    legenda = [html.Strong(titulo)] + ([html.Span(nota)] if nota else [])
    return html.Figure([html.Figcaption(legenda), dcc.Graph(id=id_, config={"displayModeBar": False})], className="figura")


def filtro(rotulo, componente, classe=""):
    return html.Div([html.Label(rotulo, htmlFor=componente.id), componente], className=f"filtro {classe}")


def numeros(itens):
    return [html.Div([html.Span(valor, className="valor"), html.Span(rotulo, className="rotulo")]) for valor, rotulo in itens]


def faixa_numeros(id_):
    return html.Div(id=id_, className="numeros", **{"aria-live": "polite"})


def tabela(d):
    fonte = {"fontFamily": "IBM Plex Sans", "fontSize": 14}
    return dash_table.DataTable(
        d.to_dict("records"), [{"name": c, "id": c} for c in d.columns], style_as_list_view=True, style_table={"overflowX": "auto"},
        style_cell={**fonte, "padding": "10px 12px", "textAlign": "left", "color": TINTA, "whiteSpace": "normal", "height": "auto"},
        style_header={"fontWeight": 600, "backgroundColor": "#f4f4f4", "borderBottom": f"1px solid {TINTA}"})


def pagina(titulo, texto, *conteudo):
    return html.Section([html.Header([html.H2(titulo), html.P(texto)], className="abertura"), *conteudo], className="pagina")


def opcoes(id_, valores, inicial):
    return dcc.RadioItems(valores, inicial, id=id_, inline=True)


# ---------- 1. a chuva ----------
ANOS = [2018, 2019, 2020, 2021]
MEDIDAS = {"media": "Chuva média por hora (mm)", "freq": "Horas com chuva (%)", "forte": "Horas de chuva forte"}
VARIAVEIS = {"umidade": "Umidade (%)", "temp": "Temperatura (°C)", "orvalho": "Ponto de orvalho (°C)", "pressao": "Pressão (hPa)"}
tela_chuva = pagina(
    "Quando chove no Recife?", "Medições de hora em hora da estação A301 do INMET, de 2018 a 2021. Entram só as 33.179 horas com todas as medições, sem contar o vento. Mude os filtros e os gráficos se atualizam.",
    html.Div([filtro("Anos", dcc.Checklist(ANOS, ANOS, id="anos", inline=True)), filtro("O que mostrar", opcoes("medida", MEDIDAS, "media"))], className="filtros"),
    faixa_numeros("numeros-chuva"),
    html.Div([grafico("chuva-mes", "Por mês"), grafico("chuva-hora", "Por hora do dia")], className="dupla"),
    grafico("chuva-mapa", "Mês e hora juntos", "Quanto mais escuro, mais chuva."),
    html.Div(filtro("Comparar horas com e sem chuva", dcc.Dropdown(VARIAVEIS, "umidade", id="variavel", clearable=False), "estreito"), className="filtros"),
    grafico("chuva-dist", "Como estava o tempo", "Parte das horas em cada faixa de valor."))

# ---------- 2. tipos de tempo ----------
tela_grupos = pagina(
    "Quais são os tipos de tempo?", "O algoritmo junta horas parecidas sem saber quanto choveu. A chuva só entra depois, para descrever cada grupo.",
    html.Div([filtro("Algoritmo", opcoes("algoritmo", ["K-Means", "HDBSCAN"], "K-Means")),
              filtro("Número de grupos (k)", dcc.Slider(2, 20, 1, value=6, id="k", marks={i: str(i) for i in range(2, 21, 2)}), "largo")], className="filtros"),
    faixa_numeros("numeros-grupos"),
    html.Div([grafico("grupos-mapa", "Horas nos dois primeiros componentes do PCA", "Cada ponto é uma hora. São 5 mil horas sorteadas."),
              grafico("grupos-silhueta", "Silhueta de cada grupo", "A altura é o tamanho. Valores negativos são horas mal encaixadas.")], className="dupla"),
    grafico("grupos-escolha", "Como escolher o k", "Cotovelo à esquerda e silhueta média à direita."),
    html.H3("O que tem em cada grupo"), html.Div(id="grupos-tabela"))

# ---------- 3. modelos ----------
tela_modelos = pagina(
    "Qual modelo avisa melhor?", "A pergunta é: vai chover 5 mm ou mais nas próximas 3 horas? Os modelos aprenderam com 2018 a 2020, e aqui você vê o teste em 2021.",
    html.Div([filtro("Modelo", opcoes("modelo", list(MODELOS), "Random Forest")), filtro("Época do ano", opcoes("epoca", ["Todas", "Chuvosa", "Seca"], "Todas")),
              filtro("Limiar do alerta (%)", dcc.Slider(1, 40, 0.1, value=7.8, id="limiar", marks={i: f"{i}%" for i in (1, 10, 20, 30, 40)}), "largo")], className="filtros"),
    html.P(id="limiar-texto", className="leitura"),
    faixa_numeros("numeros-modelos"),
    html.Div([grafico("modelo-curva", "Chuvas avisadas e alertas certos", "O ponto marca o limiar escolhido."),
              grafico("modelo-shap", "O que pesa na previsão (SHAP global)", "Participação de cada medição, nos dois modelos.")], className="dupla"),
    html.Div([html.H3("O modelo avisa antes de a chuva começar?"), html.P("Parte das chuvas avisadas, conforme o que já tinha chovido nas 3 horas anteriores. Com 5 mm ou mais, o alerta toca em quase todas as horas, por isso quase nenhuma chuva escapa.", className="leitura"), html.Div(id="modelo-faixas", className="numeros")], className="bloco"),
    html.H3("Comparação em todo o teste de 2021, com o limiar de cada modelo"), html.Div(id="modelo-tabela"))

# ---------- 4. justiça ----------
COMPARA = {"regiao": "Regiões do Brasil", "estacao": "Estação do ano (Recife)", "periodo": "Período do dia (Recife)"}
tela_justica = pagina(
    "O modelo avisa igual para todo mundo?",
    "Um modelo é justo quando avisa a mesma parte das chuvas em todos os grupos. Para comparar regiões, eu treinei os mesmos algoritmos com as 27 capitais.",
    html.Div([filtro("Comparar", opcoes("compara", COMPARA, "regiao")), filtro("Limiar", opcoes("tipo-limiar", {"único": "Um para todos", "grupo": "Um para cada grupo"}, "único"))], className="filtros"),
    faixa_numeros("numeros-justica"),
    html.P(id="justica-texto", className="leitura"),
    html.Div([grafico("justica-recall", "Chuvas avisadas", "Das chuvas relevantes, quantas tiveram alerta. A linha preta é a margem de erro de 95%."), grafico("justica-falso", "Alarme falso", "Horas sem chuva relevante em que o alerta tocou.")], className="dupla"),
    html.Div([html.Div(filtro("Região", dcc.Dropdown(["Todas"] + REGIOES, "Todas", id="regiao", clearable=False), "estreito"), className="filtros"),
              grafico("justica-capitais", "Chuvas avisadas em cada capital", "Só as capitais com dados em 2021.")], id="bloco-capitais", className="bloco"))

# ---------- 5. testar a previsão ----------
CASOS = {"quase": "27/02/2021, 6h: perdida por pouco", "avisada": "11/04/2021, 21h: chuva avisada", "perdida": "27/10/2021, 21h: chuva perdida",
         "seca": "Exemplo criado: tarde seca"}
HORA_DO_CASO = {"quase": "2021-02-27 06:00", "avisada": "2021-04-11 21:00", "perdida": "2021-10-27 21:00"}
CAMPOS = [  # coluna, rótulo, mínimo, máximo, passo, unidade
    ("temp", "Temperatura", 18, 35, 0.1, " °C"), ("umidade", "Umidade", 38, 100, 1, "%"), ("pressao", "Pressão", 1005, 1021, 0.1, " hPa"),
    ("chuva_mm", "Chuva na última hora", 0, 45, 0.2, " mm"), ("chuva_3h", "Chuva nas últimas 3 horas", 0, 80, 0.2, " mm"), ("chuva_6h", "Chuva nas últimas 6 horas", 0, 120, 0.2, " mm"),
    ("temp_var_3h", "Mudança da temperatura em 3 horas", -8, 8, 0.1, " °C"), ("umidade_var_3h", "Mudança da umidade em 3 horas", -40, 40, 1, " pontos"),
    ("pressao_var_3h", "Mudança da pressão em 3 horas", -4, 4, 0.1, " hPa"), ("mes", "Mês", 1, 12, 1, ""), ("hora", "Hora do dia", 0, 23, 1, "h")]
IDS = [c[0] for c in CAMPOS]
UNIDADE = {c[0]: c[5] for c in CAMPOS} | {"orvalho": " °C"}


def caso(chave):
    """Valores dos controles em um dos exemplos."""
    if chave == "seca":
        return dict(temp=29.5, umidade=60, pressao=1011.0, chuva_mm=0, chuva_3h=0, chuva_6h=0, temp_var_3h=2.0, umidade_var_3h=-8, pressao_var_3h=-0.5, mes=11, hora=12)
    linha = recife[recife.datetime == HORA_DO_CASO[chave]].iloc[0]
    return {c: round(float(linha[c]), 1) for c in IDS if c not in ("mes", "hora")} | {"mes": linha.datetime.month, "hora": linha.datetime.hour}


def montar(v):
    """Transforma os controles nas 14 variáveis do modelo. Um dos campos pode ser uma lista."""
    n = max(np.size(x) for x in v.values())
    d = pd.DataFrame({c: np.broadcast_to(np.asarray(x, float), n) for c, x in v.items()})
    d["chuva_3h"] = d[["chuva_mm", "chuva_3h"]].max(axis=1)  # a soma de 3h não pode ser menor que a última hora
    d["chuva_6h"] = d[["chuva_3h", "chuva_6h"]].max(axis=1)
    g = np.log(d.umidade / 100) + 17.625 * d.temp / (243.04 + d.temp)
    d["orvalho"] = 243.04 * g / (17.625 - g)  # ponto de orvalho pela fórmula de Magnus
    for nome, total in [("hora", 24), ("mes", 12)]:
        d[f"{nome}_sen"], d[f"{nome}_cos"] = np.sin(2 * np.pi * d[nome] / total), np.cos(2 * np.pi * d[nome] / total)
    return d[COLUNAS]


def escrever(coluna, valor):
    if coluna == "mes":
        return MESES[int(valor) - 1]
    return num(valor, 0 if coluna in ("hora", "umidade", "umidade_var_3h") else 1).replace(".", "") + UNIDADE[coluna]


def controle(coluna, rotulo, a, b, passo, unidade, valor):
    marcas = {1: "jan", 12: "dez"} if coluna == "mes" else {a: str(a), b: str(b)}
    return filtro(f"{rotulo} ({unidade.strip()})" if unidade.strip() not in ("", "h") else rotulo, dcc.Slider(a, b, passo, value=valor, id=f"v-{coluna}", marks=marcas))


INICIAL = caso("quase")
tela_teste = pagina(
    "E se o tempo estivesse diferente?", "Escolha um exemplo e mude as medições. A previsão usa os modelos do Recife já treinados, e o gráfico mostra o que pesou nessa hora.",
    html.Div([
        html.Div([filtro("Começar com", dcc.Dropdown(CASOS, "quase", id="caso", clearable=False)), *[controle(*c, INICIAL[c[0]]) for c in CAMPOS]], className="controles"),
        html.Div([html.Div(id="previsao", className="cartoes", **{"aria-live": "polite"}),
                  filtro("Explicar", opcoes("explicar", list(MODELOS), "Random Forest")),
                  grafico("shap-local", "O que pesou nesta previsão (SHAP local)", "Laranja aumenta o risco e azul diminui."),
                  html.Div([html.H3("O que mudaria o alerta?"), html.P("Menor mudança em uma medição só. O ponto de orvalho é recalculado quando a temperatura ou a umidade mudam.", className="leitura"), html.Div(id="contrafactual")], className="bloco")],
                 className="resultado")], className="teste"))

# ---------- aplicação ----------
app = Dash(__name__, title="Chuva no Recife", update_title=None, meta_tags=[
    {"name": "viewport", "content": "width=device-width, initial-scale=1"},
    {"name": "description", "content": "Tipos de tempo, previsão de chuva e justiça. Final de PISI3, UFRPE."}])
app.index_string = app.index_string.replace("<html>", '<html lang="pt-BR">')
server = app.server
ABAS = {"chuva": ("A chuva", tela_chuva), "grupos": ("Tipos de tempo", tela_grupos), "modelos": ("Modelos", tela_modelos), "justica": ("Justiça", tela_justica), "teste": ("Testar a previsão", tela_teste)}
app.layout = html.Div([
    html.Header([html.H1("Previsão de chuva no Recife"),
                 html.P(["Luís Gabriel Araújo do Nascimento, final de PISI3, UFRPE 2026.2. ",
                         html.A("Artigo", href="https://docs.google.com/document/d/1a1lcAwiOFRxLpirj3x_f81OGIOIxEWxc2lwt1PJtedU/edit?usp=sharing", target="_blank", rel="noopener"), " e ",
                         html.A("código no GitHub", href="https://github.com/LuisGabriel-A/pisi3-recuperacao-final", target="_blank", rel="noopener")])], className="topo"),
    dcc.Location(id="endereco"),
    dcc.Tabs([dcc.Tab(tela, label=nome, value=id_, className="aba", selected_className="aba-ativa") for id_, (nome, tela) in ABAS.items()],
             value="chuva", id="abas", className="abas", mobile_breakpoint=0),
    html.Footer("Dados: INMET. É um trabalho de faculdade. Para decidir o que fazer na chuva, siga os avisos oficiais da Defesa Civil e da APAC.", className="rodape")])


# cada tela tem o seu endereço, por exemplo /#justica
app.clientside_callback("(h) => ['chuva', 'grupos', 'modelos', 'justica', 'teste'].includes(h.slice(1)) ? h.slice(1) : 'chuva'", Output("abas", "value"), Input("endereco", "hash"))


@app.callback(Output("numeros-chuva", "children"), Output("chuva-mes", "figure"), Output("chuva-hora", "figure"), Output("chuva-mapa", "figure"), Input("anos", "value"), Input("medida", "value"))
def ver_chuva(anos, medida):
    d = horas[horas.ano.isin(anos or [])]
    if d.empty:
        vazio = arrumar(go.Figure()).add_annotation(text="Escolha pelo menos um ano.", showarrow=False, font_size=16).update_xaxes(visible=False).update_yaxes(visible=False)
        return numeros([("0", "horas medidas")]), vazio, vazio, vazio
    conta, casas = {"media": (lambda s: s.mean(), ".2f"), "freq": (lambda s: (s > 0).mean() * 100, ".1f"), "forte": (lambda s: (s > 10).sum(), ".0f")}[medida]
    mes = d.groupby("mes").chuva_mm.agg(conta).reindex(range(1, 13))
    hora = d.groupby("hora").chuva_mm.agg(conta).reindex(range(24))

    def barras(x, y, final=""):
        fig = go.Figure(go.Bar(x=x, y=y, marker_color=AZUL, hovertemplate=f"%{{x}}{final}<br>%{{y:{casas}}}<extra></extra>"))
        return arrumar(fig, 280, False, yaxis_title=MEDIDAS[medida])
    mapa = d.pivot_table(index="mes", columns="hora", values="chuva_mm", aggfunc=conta).reindex(index=range(1, 13), columns=range(24))
    calor = go.Figure(go.Heatmap(z=mapa.to_numpy(float), x=list(range(24)), y=MESES, colorscale=[[0, "#f3f8fe"], [0.5, "#78b0ee"], [1, "#0b3d78"]], xgap=2, ygap=2,
                                 colorbar=dict(thickness=10, outlinewidth=0), hovertemplate=f"%{{y}}, %{{x}}h<br>%{{z:{casas}}}<extra></extra>"))
    arrumar(calor, 380, False, xaxis=dict(title="hora do dia", dtick=2), yaxis=dict(autorange="reversed", showgrid=False))
    c = d.chuva_mm
    resumo = [(num(len(d)), "horas medidas"), (pct((c > 0).mean(), 1), "das horas têm chuva"), (num((c > 10).sum()), "horas de chuva forte, acima de 10 mm"), (num(c.max(), 1) + " mm", "maior chuva em uma hora")]
    return numeros(resumo), barras(MESES, mes), barras(list(range(24)), hora, "h").update_xaxes(dtick=2), calor


@app.callback(Output("chuva-dist", "figure"), Input("variavel", "value"), Input("anos", "value"))
def ver_distribuicao(variavel, anos):
    d, fig = horas[horas.ano.isin(anos or [])], go.Figure()
    bordas = np.histogram_bin_edges(horas[variavel], 30)
    for nome, parte, cor, fundo in [("Sem chuva", d[d.chuva_mm == 0], "#8c8c8c", "rgba(140,140,140,.2)"), ("Com chuva", d[d.chuva_mm > 0], AZUL, "rgba(37,125,224,.18)")]:
        n, _ = np.histogram(parte[variavel], bordas)
        fig.add_scatter(x=(bordas[1:] + bordas[:-1]) / 2, y=n / max(n.sum(), 1) * 100, name=nome, mode="lines", line=dict(color=cor, width=2), fill="tozeroy", fillcolor=fundo,
                        hovertemplate=f"{nome}<br>%{{x:.1f}}: %{{y:.1f}}% das horas<extra></extra>")
    return arrumar(fig, 300, xaxis_title=VARIAVEIS[variavel], yaxis_title="% das horas")


def cores(n):
    """Até 8 grupos, uma cor para cada. Acima disso, uma escala do mais frio ao mais quente."""
    if n <= 8:
        return GRUPOS[:n]
    escala = np.array([[11, 61, 120], [120, 176, 238], [250, 214, 150], [190, 70, 20]])
    return ["rgb(" + ",".join(str(int(np.interp(p, np.linspace(0, 1, 4), escala[:, c]))) for c in range(3)) + ")" for p in np.linspace(0, 1, n)]


@app.callback(Output("numeros-grupos", "children"), Output("grupos-mapa", "figure"), Output("grupos-silhueta", "figure"), Output("grupos-escolha", "figure"), Output("grupos-tabela", "children"),
              Output("k", "disabled"), Input("algoritmo", "value"), Input("k", "value"))
def ver_grupos(algoritmo, k):
    if k is None:  # campo apagado
        raise PreventUpdate
    kmeans = algoritmo == "K-Means"
    rotulo = horas[f"k{k}"] if kmeans else horas.hdbscan  # no HDBSCAN, 0 é ruído
    nomes = {g: f"{'G' if kmeans else 'H'}{g}" for g in sorted(rotulo.unique()) if g > 0}
    paleta = dict(zip(nomes, cores(len(nomes))))

    mapa, perto, pontos = go.Figure(), rotulo.loc[PONTOS], horas.loc[PONTOS]
    if not kmeans:
        r = pontos[perto == 0]
        mapa.add_scatter(x=r.pc1, y=r.pc2, mode="markers", name="Ruído", marker=dict(size=4, color=CINZA, opacity=.5), hoverinfo="skip")
    for g, nome in nomes.items():
        p = pontos[perto == g]
        mapa.add_scatter(x=p.pc1, y=p.pc2, mode="markers", name=nome, marker=dict(size=5, color=paleta[g], opacity=.65), customdata=p[["temp", "umidade", "chuva_mm"]],
                         hovertemplate=nome + "<br>%{customdata[0]:.1f} °C, %{customdata[1]:.0f}% de umidade<br>%{customdata[2]:.1f} mm de chuva<extra></extra>")
    arrumar(mapa, 430, xaxis=dict(title="componente 1", showgrid=True, gridcolor="#ececec"), yaxis_title="componente 2")

    sil = go.Figure()
    if kmeans:
        s, base = silhuetas[silhuetas.k == k], 0
        for g, nome in nomes.items():
            v = np.sort(s[s.grupo == g].silhueta)
            sil.add_scatter(x=v, y=np.arange(base, base + len(v)), fill="tozerox", mode="lines", line=dict(color=paleta[g], width=.5), fillcolor=paleta[g], name=nome, hovertemplate=nome + "<br>silhueta %{x:.2f}<extra></extra>")
            sil.add_annotation(x=-.32, y=base + len(v) / 2, text=nome, showarrow=False, font_size=12 if k <= 12 else 9)
            base += len(v) + 45
        sil.add_vline(x=s.silhueta.mean(), line=dict(color=TINTA, dash="dash", width=1))
        arrumar(sil, 430, False, xaxis=dict(title="silhueta", range=[-.36, .75]), yaxis_visible=False)
    else:
        sil.add_annotation(text="O HDBSCAN não usa k.<br>Sem o ruído, a silhueta dele é 0,44.<br>Nessas mesmas horas, um K-Means<br>com 3 grupos faz 0,46.", showarrow=False, font_size=15, xref="paper", yref="paper", x=.5, y=.5)
        arrumar(sil, 430, False, xaxis_visible=False, yaxis_visible=False)

    esc = make_subplots(1, 2, horizontal_spacing=.1)
    for i, (col, titulo) in enumerate([("inercia", "inércia"), ("silhueta", "silhueta média")], 1):
        esc.add_scatter(x=escolha.k, y=escolha[col], mode="lines+markers", line=dict(color=AZUL, width=2), marker_size=6, row=1, col=i, hovertemplate="k = %{x}<br>%{y:.3~f}<extra></extra>")
        if kmeans:
            e = escolha[escolha.k == k]
            esc.add_scatter(x=e.k, y=e[col], mode="markers+text", text=[f"k = {k}"], textposition="top right", marker=dict(size=13, color="white", line=dict(color=TINTA, width=2)), row=1, col=i, hoverinfo="skip")
        esc.update_yaxes(title=titulo, row=1, col=i)
        esc.update_xaxes(title="k", dtick=2, range=[1.3, 21], row=1, col=i)
    arrumar(esc, 280, False)

    g = horas.groupby(rotulo)
    forte = g.chuva_mm.agg(lambda s: (s > 10).sum())
    maior, parte = forte[forte.index > 0].idxmax(), g.size() / len(horas)
    descricao = {"Como é": [DESCRICAO[i] for i in forte.index]} if kmeans and k == 6 else {}
    t = pd.DataFrame({"Grupo": [nomes.get(i, "Ruído") for i in forte.index], **descricao, "Horas": [pct(v, 1) for v in parte], "Temperatura": [num(v, 1) + " °C" for v in g.temp.mean()],
                      "Umidade": [num(v) + "%" for v in g.umidade.mean()], "Orvalho": [num(v, 1) + " °C" for v in g.orvalho.mean()], "Pressão": [num(v, 1).replace(".", "") + " hPa" for v in g.pressao.mean()],
                      "Horas com chuva": [pct(v, 1) for v in g.chuva_mm.agg(lambda s: (s > 0).mean())], "Parte da chuva forte": [pct(v) for v in forte / forte.sum()]})
    segundo = (num(escolha.loc[escolha.k == k, "silhueta"].iloc[0], 2), "silhueta média") if kmeans else (pct(parte[0]), "das horas viram ruído")
    resumo = [(str(len(nomes)), "grupos"), segundo, (pct(forte[maior] / forte.sum()), f"da chuva forte está no {nomes[maior]}"), (pct(parte[maior]), f"das horas são do {nomes[maior]}")]
    return numeros(resumo), mapa, sil, esc, tabela(t), not kmeans


@app.callback(Output("limiar", "value"), Input("modelo", "value"))
def limiar_do_modelo(modelo):
    return round(limiares["Recife"][modelo]["único"] * 100, 1)


@app.callback(Output("limiar-texto", "children"), Output("numeros-modelos", "children"), Output("modelo-curva", "figure"), Output("modelo-faixas", "children"), Output("modelo-tabela", "children"),
              Input("modelo", "value"), Input("epoca", "value"), Input("limiar", "value"))
def ver_modelo(modelo, epoca, limiar):
    if limiar is None:  # campo apagado
        raise PreventUpdate
    d = recife if epoca == "Todas" else recife[recife.estacao == epoca]
    real, exato = d.real.to_numpy() == 1, limiares["Recife"][modelo]["único"]
    corte = exato if limiar == round(exato * 100, 1) else limiar / 100  # no valor escolhido, usa o limiar exato do notebook
    a = d[modelo].to_numpy() >= corte
    resumo = [(pct(a[real].mean()), f"das chuvas avisadas ({num((a & real).sum())} de {num(real.sum())})"), (pct(real[a].mean()) if a.any() else "0%", "dos alertas estavam certos"),
              (num((a & ~real).sum()), "alarmes falsos"), (num((~a & real).sum()), "chuvas perdidas")]
    fig = go.Figure()
    for n in MODELOS:
        p = d[n].to_numpy()
        curva = [((p[real] >= c).mean() * 100, real[p >= c].mean() * 100) for c in np.quantile(p, np.linspace(0, .9995, 250))]
        fig.add_scatter(x=[c[0] for c in curva], y=[c[1] for c in curva], mode="lines", name=n, line=dict(color=COR[n], width=2), opacity=1 if n == modelo else .35,
                        hovertemplate=n + "<br>%{x:.0f}% das chuvas avisadas<br>%{y:.0f}% dos alertas certos<extra></extra>")
    if a.any():
        fig.add_scatter(x=[a[real].mean() * 100], y=[real[a].mean() * 100], mode="markers", showlegend=False, marker=dict(size=14, color=COR[modelo], line=dict(color="white", width=2)), hoverinfo="skip")
    arrumar(fig, 400, xaxis=dict(title="% das chuvas avisadas (recall)", range=[0, 101]), yaxis=dict(title="% dos alertas certos (precisão)", range=[0, 101]))
    linhas, r = [], recife.real == 1
    for n in [*MODELOS, *REGRAS]:
        al = recife.chuva_3h.round(1) >= REGRAS[n] if n in REGRAS else recife[n] >= limiares["Recife"][n]["único"]
        rec, pre = al[r].mean(), r[al].mean()
        auc = {f"PR-AUC {e}": num(metricas[n][e], 2) if n in metricas else "" for e in ("treino", "validação", "teste")}
        linhas.append({"Modelo": n, **auc, "Chuvas avisadas": pct(rec, 1), "Alertas certos": pct(pre, 1), "F2": num(5 * pre * rec / (4 * pre + rec), 2), "Alarmes falsos": num((al & ~r).sum()), "Acurácia": pct((al == r).mean(), 1)})
    texto = f"O limiar é a chance de chuva a partir da qual o alerta toca. Na validação, eu escolhi {num(exato * 100, 1)}% para este modelo. Se você baixar, ele avisa mais chuvas e erra mais alertas."
    nota = ("As regras não usam modelo. A simples avisa quando já choveu 5 mm ou mais nas últimas 3 horas. A calibrada usa 1,2 mm, o valor com maior F2 na validação. "
            "A regra simples tem a maior acurácia e mesmo assim perde 6 em cada 10 chuvas. No Random Forest, a PR-AUC cai do treino para a validação, sinal de overfitting.")
    antes = d.chuva_3h.to_numpy().round(1)
    faixas = [("sem chuva nas 3 horas anteriores", antes == 0), ("com menos de 5 mm", (antes > 0) & (antes < 5)), ("com 5 mm ou mais", antes >= 5)]
    faixas = [(pct(a[real & m].mean()) if (real & m).any() else "sem casos", f"{nome} ({num((real & m).sum())} horas). O alarme falso é de {pct(a[~real & m].mean())}.") for nome, m in faixas]
    return texto, numeros(resumo), fig, numeros(faixas), [tabela(pd.DataFrame(linhas)), html.P(nota, className="leitura nota")]


@app.callback(Output("modelo-shap", "figure"), Input("modelo", "value"))
def ver_shap(modelo):
    d = shap_global.sort_values(modelo)
    fig = go.Figure([go.Bar(y=[NOMES[v] for v in d.variavel], x=d[n], name=n, orientation="h", marker_color=COR[n], opacity=1 if n == modelo else .35, hovertemplate="%{y}<br>" + n + ": %{x:.1f}%<extra></extra>") for n in MODELOS])
    return arrumar(fig, 400, barmode="group", xaxis_title="% do SHAP total", yaxis_showgrid=False)


def margem(d, alerta, alvo, coluna, grupos):
    """Intervalo de 95%: sorteia dias inteiros mil vezes, como nos notebooks."""
    dias = pd.factorize(d.datetime.dt.normalize())[0]
    n = dias.max() + 1
    rng = np.random.default_rng(42)
    pesos = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)])
    saida = []
    for g in grupos:
        m = ((d[coluna] == g) & (d.real == alvo)).to_numpy()
        total, certos = np.bincount(dias[m], minlength=n), np.bincount(dias[m], alerta.to_numpy()[m], minlength=n)
        saida.append(np.nanpercentile((pesos @ certos) / np.where((s := pesos @ total) > 0, s, np.nan) * 100, [2.5, 97.5]))
    return np.array(saida)


@app.callback(Output("numeros-justica", "children"), Output("justica-texto", "children"), Output("justica-recall", "figure"), Output("justica-falso", "figure"), Output("bloco-capitais", "style"),
              Input("compara", "value"), Input("tipo-limiar", "value"))
def ver_justica(compara, tipo):
    d, base = (brasil, "Brasil") if compara == "regiao" else (recife, "Recife")
    grupos = {"regiao": REGIOES, "estacao": ["Chuvosa", "Seca"], "periodo": ["Madrugada", "Manhã", "Tarde", "Noite"]}[compara]
    ajustado, r = tipo == "grupo" and compara != "periodo", {}
    for n in MODELOS:
        lim = limiares[base][n]
        a = d[n] >= (d[compara].map(lim) if ajustado else lim["único"])
        r[n] = pd.DataFrame({"recall": a[d.real == 1].groupby(d[compara]).mean() * 100, "falso": a[d.real == 0].groupby(d[compara]).mean() * 100}).loc[grupos]
        for col, alvo in (("recall", 1), ("falso", 0)):
            r[n][[f"{col}_min", f"{col}_max"]] = margem(d, a, alvo, compara, grupos)

    def barras(col, teto):
        fig = go.Figure([go.Bar(x=grupos, y=r[n][col], name=n, marker_color=COR[n], text=[num(v) + "%" for v in r[n][col]], textposition="inside", insidetextanchor="start", textfont_color=TINTA, textangle=0,
                                error_y=dict(array=r[n][f"{col}_max"] - r[n][col], arrayminus=r[n][col] - r[n][f"{col}_min"], color=TINTA, thickness=1, width=4),
                                customdata=r[n][[f"{col}_min", f"{col}_max"]], hovertemplate="%{x}<br>" + n + ": %{y:.1f}%<br>margem de %{customdata[0]:.0f}% a %{customdata[1]:.0f}%<extra></extra>") for n in MODELOS])
        return arrumar(fig, 360, barmode="group", yaxis=dict(range=[0, teto], ticksuffix="%"))
    dif, rf = {n: num(np.ptp(r[n].recall)) + " pontos" for n in MODELOS}, r["Random Forest"].recall
    resumo = [(dif["Random Forest"], "de diferença entre os grupos no Random Forest"), (dif["Regressão Logística"], "de diferença na Regressão Logística"),
              (rf.idxmin(), f"recebe menos aviso do Random Forest ({num(rf.min())}% das chuvas)")]
    if compara == "periodo" and tipo == "grupo":
        texto = "Para o período do dia eu não ajustei limiares. Os gráficos mostram o limiar único."
    elif ajustado:
        texto = "Cada grupo tem o seu limiar, escolhido na validação. A diferença diminui, e o preço aparece no alarme falso."
    else:
        texto = "Todos os grupos usam o mesmo limiar."
        texto += "" if compara == "periodo" else " Troque para um limiar em cada grupo e veja a diferença mudar."
    return numeros(resumo), texto, barras("recall", 105), barras("falso", 60), None if compara == "regiao" else {"display": "none"}


@app.callback(Output("justica-capitais", "figure"), Input("regiao", "value"), Input("tipo-limiar", "value"))
def ver_capitais(regiao, tipo):
    d = brasil[brasil.real == 1]
    d = d if regiao == "Todas" else d[d.regiao == regiao]
    t = pd.DataFrame({n: (d[n] >= (d.regiao.map(limiares["Brasil"][n]) if tipo == "grupo" else limiares["Brasil"][n]["único"])).groupby(d.capital).mean() * 100 for n in MODELOS}).sort_values("Random Forest")
    fig = go.Figure([go.Scatter(x=t[n], y=t.index, mode="markers", name=n, marker=dict(size=15 if n.startswith("Reg") else 9, color=COR[n]), hovertemplate="%{y}<br>" + n + ": %{x:.0f}%<extra></extra>") for n in MODELOS])
    return arrumar(fig, 110 + 26 * len(t), xaxis=dict(range=[0, 101], ticksuffix="%", showgrid=True, gridcolor="#ececec"))


@app.callback([Output(f"v-{c}", "value") for c in IDS], Input("caso", "value"), prevent_initial_call=True)
def carregar_caso(chave):
    v = caso(chave)
    return [v[c] for c in IDS]


def explicar(modelo, X):
    """SHAP de uma hora só. Na Regressão Logística ele é o peso vezes o valor padronizado."""
    m = MODELOS[modelo]
    v = explica_rf(X).values[0, :, 1] if modelo == "Random Forest" else m["modelo"].coef_[0] * m["escala"].transform(X)[0]
    s = pd.Series(v, COLUNAS).groupby(lambda c: FAMILIA.get(c, c)).sum()
    return s[s.abs().sort_values().index]


def contrafactual(modelo, v):
    """Para cada medição, procura o valor mais próximo que inverte o alerta, no mesmo passo do controle."""
    m, lim, testes = MODELOS[modelo], limiares["Recife"][modelo]["único"], {}
    for c, _, a, b, passo, _ in CAMPOS:
        if c in ("mes", "hora"):  # não são medições, ninguém muda o mês
            continue
        teste = np.round(np.arange(a, b + passo / 2, passo), 1)
        # a umidade de 3 horas antes também precisa ficar entre 0 e 100%
        if c == "umidade":
            teste = teste[(teste - v["umidade_var_3h"] >= 0) & (teste - v["umidade_var_3h"] <= 100)]
        if c == "umidade_var_3h":
            teste = teste[(v["umidade"] - teste >= 0) & (v["umidade"] - teste <= 100)]
        # a chuva em 1h, 3h e 6h precisa continuar em ordem
        if c in ("chuva_mm", "chuva_3h"):
            teste = teste[teste <= v["chuva_3h" if c == "chuva_mm" else "chuva_6h"]]
        if c in ("chuva_3h", "chuva_6h"):
            teste = teste[teste >= v["chuva_mm" if c == "chuva_3h" else "chuva_3h"]]
        if len(teste):
            testes[c] = teste
    # uma previsão só para todos os valores, porque é bem mais rápido
    alerta = m.predict_proba(pd.concat([montar(v), *(montar({**v, c: t}) for c, t in testes.items())]))[:, 1] >= lim
    agora, linhas, k = alerta[0], [], 1
    for c, rotulo, a, b, *_ in CAMPOS:
        if c not in testes:
            continue
        virou = testes[c][alerta[k:k + len(testes[c])] != agora]
        k += len(testes[c])
        if len(virou):
            alvo = virou[np.abs(virou - v[c]).argmin()]
            linhas.append((abs(alvo - v[c]) / (b - a), {"Medição": rotulo, "Agora": escrever(c, v[c]), "Passaria para": escrever(c, alvo)}))
    if not linhas:
        return html.P("Nenhuma medição sozinha muda o alerta. Seria preciso mudar mais de uma.")
    frase = f"{'Na' if modelo.startswith('Reg') else 'No'} {modelo}, o alerta {'deixaria de tocar' if agora else 'passaria a tocar'} com qualquer uma destas mudanças:"
    return [html.P(frase), tabela(pd.DataFrame([x for _, x in sorted(linhas, key=lambda t: t[0])]))]


@app.callback(Output("previsao", "children"), Output("shap-local", "figure"), Output("contrafactual", "children"), Input("explicar", "value"), Input("caso", "value"), *[Input(f"v-{c}", "value") for c in IDS])
def prever(modelo, chave, *valores):
    if None in valores:  # campo apagado
        raise PreventUpdate
    v = dict(zip(IDS, valores))
    v["chuva_3h"] = max(v["chuva_mm"], v["chuva_3h"])
    v["chuva_6h"] = max(v["chuva_3h"], v["chuva_6h"])
    X, X0, blocos = montar(v), montar(caso(chave)), []
    for n, m in MODELOS.items():
        p, p0, lim = m.predict_proba(X)[0, 1], m.predict_proba(X0)[0, 1], limiares["Recife"][n]["único"]
        casas = 2 if pct(p, 1) == pct(lim, 1) else 1  # perto do limite, mostra a diferença
        antes = f"No exemplo original, a chance era {pct(p0, 1)}." if abs(p - p0) >= 5e-4 else "Mude uma medição para comparar."
        blocos.append(html.Div([html.H3(n), html.Span(pct(p, casas), className="valor"), html.Strong("O alerta toca" if p >= lim else "Sem alerta", className="alerta sim" if p >= lim else "alerta nao"),
                                html.P(f"O alerta toca a partir de {pct(lim, casas)}. {antes}")], className="cartao"))
    if not horas.orvalho.min() <= X.orvalho[0] <= horas.orvalho.max():
        blocos.append(html.P(f"Cuidado: com essa temperatura e essa umidade, o ponto de orvalho seria {num(X.orvalho[0], 1)} °C. Isso nunca aconteceu na base do Recife, então a previsão é menos confiável.", className="aviso"))
    s, linha = explicar(modelo, X), X.iloc[0]
    texto = lambda c: MESES[int(v["mes"]) - 1] if c == "mês" else f"{int(v['hora'])}h" if c == "hora do dia" else escrever(c, linha[c])
    vezes, eixo = (100, "pontos de probabilidade") if modelo == "Random Forest" else (1, "log da chance")
    fig = go.Figure(go.Bar(x=s * vezes, y=[f"{NOMES[c]}: {texto(c)}" for c in s.index], orientation="h", marker_color=[LARANJA if x > 0 else AZUL for x in s], hovertemplate="%{y}<br>%{x:+.2f}<extra></extra>"))
    arrumar(fig, 420, False, xaxis=dict(title=eixo, zeroline=True, zerolinecolor=TINTA), yaxis_showgrid=False)
    return blocos, fig, contrafactual(modelo, v)


if __name__ == "__main__":
    app.run(debug=False, port=8050)
