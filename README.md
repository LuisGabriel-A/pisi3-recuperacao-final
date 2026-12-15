# Previsão de chuva no Recife

Trabalho individual da final de PISI3 (BSI, UFRPE, 2026.2), feito por **Luís Gabriel Araújo do Nascimento**.

O trabalho usa dados de hora em hora de uma estação meteorológica do Recife para responder a duas perguntas:

1. **Existem tipos de tempo parecidos, e algum deles concentra a chuva forte?** (clusterização)
2. **Com o que se sabe agora, vai chover 5 mm ou mais nas próximas 3 horas?** (classificação)

## Principais resultados

- **Um grupo concentra a chuva forte.** Noites úmidas, mais comuns de março a maio, são 21% das horas e reúnem 68% da chuva forte.
- **O Random Forest foi melhor no geral.** A Regressão Logística avisa mais chuvas (82% contra 70%), mas com o dobro de alarmes falsos.
- **Os modelos não são igualmente justos o ano todo.** Os dois avisam bem menos chuvas na estação seca. Um limiar para cada estação diminui essa diferença.

## Onde ver cada parte

| Etapa | O que tem | Arquivo |
|---|---|---|
| 1. Análise exploratória | Dados faltantes, distribuição da chuva, padrões por mês e hora, correlações | [01_eda.ipynb](notebooks/01_eda.ipynb) |
| 2. Clusterização | PCA, K-Means com k de 2 a 20, silhueta por cluster, HDBSCAN e análise dos grupos | [02_clusterizacao.ipynb](notebooks/02_clusterizacao.ipynb) |
| 3. Classificação, SHAP e justiça | Regressão Logística e Random Forest, validação cruzada, SHAP global e local, desempenho por grupo | [03_classificacao.ipynb](notebooks/03_classificacao.ipynb) |

Os notebooks já estão executados, então dá para ver os gráficos direto no GitHub. Depois de cada resultado há uma **Leitura**, que explica o que ele mostra.

## A base de dados

Os dados são da estação automática **A301 (Recife)**, do [INMET](https://portal.inmet.gov.br/dadoshistoricos), de janeiro de 2018 a novembro de 2021. São 33.371 horas. Cada linha é uma hora.

| Grupo de variáveis | Unidade | Uso |
|---|---|---|
| Chuva | mm por hora | Descreve os grupos e define o que o modelo prevê |
| Pressão | hPa | Clusterização e classificação |
| Temperatura e ponto de orvalho | °C | Clusterização e classificação |
| Umidade | % | Clusterização e classificação |
| Vento (velocidade, direção e rajada) | m/s e graus | Não usado, porque falta em cerca de 35% das horas |

Dois cuidados com os dados:

- O INMET registra as horas em UTC. Aqui elas foram convertidas para o horário do Recife (3 horas a menos).
- A chuva forte (mais de 10 mm em uma hora) aparece em só 0,32% das horas. Por isso a acurácia não serve sozinha para avaliar os modelos.

O arquivo limpo, [inmet_a301_recife_2018_2021.csv](dados/inmet_a301_recife_2018_2021.csv), veio do projeto em grupo da disciplina. As análises deste repositório foram refeitas para a final.

## Clusterização

As 12 variáveis de pressão, temperatura, ponto de orvalho e umidade foram padronizadas e reduzidas a 3 componentes com PCA, que guardam 97,8% da informação. Só depois disso foi escolhido o número de grupos.

![Cotovelo e silhueta média para k de 2 a 20](figuras/escolha_do_k.png)

O k = 6 está na região do cotovelo e tem a maior silhueta entre k = 5 e k = 20. O gráfico abaixo mostra o tamanho e a qualidade de cada cluster.

![Silhueta por cluster para k igual a 2, 4, 6 e 8](figuras/silhueta_por_cluster.png)

Os dois algoritmos foram comparados. O K-Means agrupa todas as horas. O HDBSCAN achou 3 grupos e marcou 77% das horas como ruído, sinal de que o tempo muda aos poucos.

![Grupos do K-Means e do HDBSCAN](figuras/kmeans_hdbscan.png)

| Grupo | Como é | Horas | Parte da chuva forte |
|---|---|---|---|
| G1 | Noites frias e úmidas, de junho a setembro | 18% | 21% |
| **G2** | **Noites úmidas, mais comuns de março a maio** | **21%** | **68%** |
| G3 | Fim da tarde e noite, de outubro a janeiro | 18% | 0% |
| G4 | Pressão alta e ar mais seco, de julho a setembro | 14% | 0% |
| G5 | Manhãs quentes e úmidas, de fevereiro a maio | 12% | 10% |
| G6 | Tardes quentes e secas, de outubro a março | 17% | 0% |

## Classificação

Os dois modelos aprendem com 2018 a 2020 e são testados em 2021, um ano que eles nunca viram.

| No teste (2021) | Regressão Logística | Random Forest |
|---|---|---|
| PR-AUC (qualidade geral para classe rara) | 0,35 | **0,38** |
| Recall (chuvas que foram avisadas) | **82%** | 70% |
| Precisão (alertas que estavam certos) | 13% | **21%** |
| PR-AUC no treino e na validação cruzada | 0,24 e 0,24 | 0,31 e 0,24 |

O Random Forest tem sinal de overfitting, porque vai melhor no treino do que na validação. A Regressão Logística não tem.

### SHAP: o que pesa na previsão

![Participação de cada variável na previsão dos dois modelos](figuras/shap_comparacao.png)

O Random Forest se apoia na chuva das últimas horas. A Regressão Logística se apoia na umidade e no ponto de orvalho. O notebook também explica duas previsões específicas, uma chuva avisada e uma perdida.

### Justiça: o modelo funciona igual para todos os grupos?

![Recall por estação do ano e por período do dia](figuras/justica_recall.png)

A base não tem dados de pessoas, então os grupos são a estação do ano e o período do dia. As linhas pretas mostram a margem de erro de 95%. Com um limiar para cada estação, a distância entre a chuvosa e a seca cai de 34 para 6 pontos na Regressão Logística e de 31 para 13 no Random Forest, com mais alarmes falsos na seca.

## Limitações

- É uma única estação, que não representa todos os bairros do Recife.
- A maioria dos alertas ainda é alarme falso. O modelo serve como estudo e não substitui um alerta oficial.
- São poucos casos de chuva forte, então os números sobre ela têm margem de erro grande.

## Organização do código

```
dados/             base do INMET já limpa
notebooks/
  01_eda.ipynb                análise exploratória
  02_clusterizacao.ipynb      PCA, K-Means e HDBSCAN
  03_classificacao.ipynb      modelos, SHAP e justiça
  preparo.py                  leitura dos dados e criação das variáveis
figuras/           gráficos usados nesta página
requirements.txt   bibliotecas e versões
```

## Como executar

O trabalho foi feito com Python 3.12. No Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks
```

## Artigo

O texto completo está no [artigo do trabalho](https://docs.google.com/document/d/1a1lcAwiOFRxLpirj3x_f81OGIOIxEWxc2lwt1PJtedU/edit?usp=sharing).
