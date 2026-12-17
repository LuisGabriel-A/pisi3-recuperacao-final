# Previsão de chuva no Recife

Trabalho individual da final de PISI3 (BSI, UFRPE, 2026.2), feito por **Luís Gabriel Araújo do Nascimento**.

**[Painel interativo](https://chuva-recife.onrender.com)** · **[Artigo](https://docs.google.com/document/d/1a1lcAwiOFRxLpirj3x_f81OGIOIxEWxc2lwt1PJtedU/edit?usp=sharing)** · **[Notebooks](#onde-ver-cada-parte)**

Eu usei dados de hora em hora de uma estação meteorológica do Recife para responder a duas perguntas. Para comparar as regiões, usei também as outras capitais do Brasil.

1. **As horas do Recife formam tipos de tempo, e algum deles concentra a chuva forte?** (clusterização)
2. **Com as medições de agora, é possível prever 5 mm ou mais de chuva nas próximas 3 horas, e o acerto é igual em épocas, horários e regiões diferentes?** (classificação e justiça)

## Principais resultados

- Eu encontrei seis tipos de tempo. Um deles, o das noites úmidas, tem 21% das horas e reúne 68% da chuva forte.
- Entre os dois modelos, o Random Forest foi melhor no geral. A Regressão Logística avisa mais chuvas (82% contra 70%), mas com o dobro de alarmes falsos.
- Quando já choveu bastante, os modelos avisam quase todas as chuvas, mas com muitos alarmes falsos. Se não choveu nas últimas 3 horas, o Random Forest avisa só 10% das chuvas e a Regressão Logística 43%.
- No Recife, o Random Forest avisa 76% das chuvas na época chuvosa e 45% na seca. Com um limiar para cada época, essa diferença caiu de 31 para 13 pontos. O limiar é a chance de chuva a partir da qual o alerta toca.
- No Brasil, o Random Forest avisa 66% das chuvas no Sul e só 41% no Centro-Oeste. Com um limiar para cada região, a diferença caiu de 25 para 9 pontos, mas entre as capitais ela quase não mudou.

## Painel interativo

**[Abrir o painel: chuva-recife.onrender.com](https://chuva-recife.onrender.com)**

Eu montei um painel em Dash com os resultados. Nele, você muda os filtros, escolhe o limiar do alerta e testa a previsão com outros valores. A hospedagem é gratuita, então a primeira abertura pode demorar cerca de 1 minuto.

[![Tela para testar a previsão, com a chance de chuva nos dois modelos e o SHAP da hora escolhida](figuras/painel_teste.png)](https://chuva-recife.onrender.com/#teste)

| Tipos de tempo | Modelos |
|---|---|
| [![Horas coloridas por grupo no plano do PCA](figuras/painel_grupos.png)](https://chuva-recife.onrender.com/#grupos) | [![Curva de chuvas avisadas e alertas certos](figuras/painel_modelos.png)](https://chuva-recife.onrender.com/#modelos) |
| **Justiça** | **A chuva no Recife** |
| [![Chuvas avisadas em cada região](figuras/painel_justica.png)](https://chuva-recife.onrender.com/#justica) | [![Chuva por mês](figuras/painel_chuva.png)](https://chuva-recife.onrender.com/#chuva) |

| Tela | O que você pode fazer |
|---|---|
| [A chuva](https://chuva-recife.onrender.com/#chuva) | Filtrar por ano e trocar a medida |
| [Tipos de tempo](https://chuva-recife.onrender.com/#grupos) | Trocar o algoritmo e mudar o k de 2 a 20 |
| [Modelos](https://chuva-recife.onrender.com/#modelos) | Trocar o modelo, a época do ano e o limiar, e ver o que acontece com os alarmes falsos |
| [Justiça](https://chuva-recife.onrender.com/#justica) | Comparar regiões, estações do ano e períodos do dia. Nas regiões e nas estações, dá para usar um limiar para cada grupo |
| [Testar a previsão](https://chuva-recife.onrender.com/#teste) | Mudar as medições, ver a nova chance de chuva, o que pesou nela e qual mudança viraria o alerta |

## Onde ver cada parte

| Etapa | O que tem | Arquivo |
|---|---|---|
| 1. Análise exploratória | Dados faltantes, distribuição da chuva, padrões por mês e hora, correlações | [01_eda.ipynb](notebooks/01_eda.ipynb) |
| 2. Clusterização | PCA, K-Means com k de 2 a 20, silhueta por cluster, HDBSCAN e análise dos grupos | [02_clusterizacao.ipynb](notebooks/02_clusterizacao.ipynb) |
| 3. Classificação, SHAP e justiça | Regressão Logística e Random Forest, validação cruzada, SHAP global e local, desempenho por grupo | [03_classificacao.ipynb](notebooks/03_classificacao.ipynb) |
| 4. Justiça por região | Os mesmos dois algoritmos treinados com as 27 capitais e comparados nas 5 regiões do Brasil | [04_justica_regioes.ipynb](notebooks/04_justica_regioes.ipynb) |

Eu já executei os notebooks, então você consegue ver os gráficos direto no GitHub. Depois dos resultados, eu escrevi uma **Leitura** que explica o que eles mostram.

### Dois treinos diferentes

Os notebooks 03 e 04 usam os mesmos algoritmos e a mesma pergunta de previsão, mas são modelos separados:

| | Notebook 03 | Notebook 04 |
|---|---|---|
| Aprende com | Só o Recife, de 2018 a 2020 | As 27 capitais juntas, de 2018 a 2020 |
| É testado em | Recife, 2021 | Capitais com dados em 2021 (17 das 27) |
| Compara | Estação chuvosa e seca, e períodos do dia | Norte, Nordeste, Centro-Oeste, Sudeste e Sul |

Eu não testei o modelo do Recife no resto do Brasil, porque ele nunca viu o clima dos outros lugares. No notebook 04, eu treinei de novo com todas as capitais e só depois comparei as regiões.

## A base de dados

### Recife (notebooks 01, 02 e 03)

Eu usei os dados da estação automática **A301 (Recife)**, do [INMET](https://portal.inmet.gov.br/dadoshistoricos). Eles vão de janeiro de 2018 a novembro de 2021 e somam 33.371 horas, e 33.179 têm todas as medições, sem contar o vento. Cada linha é uma hora. O [dicionário de dados](dados/README.md) explica cada coluna.

| Grupo de variáveis | Unidade | Uso |
|---|---|---|
| Chuva | mm por hora | Descrição dos grupos e classificação |
| Pressão | hPa | Clusterização e classificação |
| Temperatura e ponto de orvalho | °C | Clusterização e classificação |
| Umidade | % | Clusterização e classificação |
| Mês e hora do dia | | Classificação |
| Vento (velocidade, direção e rajada) | m/s e graus | Tirei, porque falta em cerca de 35% das horas |

Eu tomei dois cuidados com os dados:

- O INMET registra as horas em UTC. Eu converti tudo para o horário do Recife, que tem 3 horas a menos.
- A chuva que os modelos tentam prever (5 mm ou mais em 3 horas) acontece em só 3,3% das horas do treino e 4,9% do teste. Por isso eu não avalio os modelos só pela acurácia. Ela é diferente da chuva forte, que é mais de 10 mm em uma hora e aparece em 0,32% das horas.

O arquivo limpo, [inmet_a301_recife_2018_2021.csv](dados/inmet_a301_recife_2018_2021.csv), veio do projeto em grupo da disciplina. Eu refiz todas as análises para a final.

### Capitais (notebook 04)

Os dados de 2018 a 2021 vieram direto do INMET, com uma estação automática em cada capital. São 770 mil horas. Uma estação só entra em um ano se mediu tudo em pelo menos metade das horas, por isso 10 capitais ficaram fora do teste de 2021. Também tirei valores impossíveis, como a hora em que o sensor de Belém marcou -5 °C.

O arquivo pronto é [inmet_capitais_2018_2021.csv.gz](dados/inmet_capitais_2018_2021.csv.gz), e o programa que monta esse arquivo é [preparar_capitais.py](dados/preparar_capitais.py).

## Análise exploratória

![Chuva média por mês e por hora do dia](figuras/chuva_por_mes_e_hora.png)

- Chove mais de abril a agosto, e mais de madrugada do que à tarde.
- Nas horas com chuva, a umidade mediana sobe de 75% para 91%, e a temperatura cai de 26,2 °C para 23,8 °C.
- Em 86,3% das horas não choveu. Em 0,2%, a chuva não foi medida.

![Correlação entre as variáveis](figuras/correlacao.png)

A umidade e a temperatura andam em sentidos opostos (-0,87). Como as variáveis repetem informação, faz sentido reduzir a dimensão antes de agrupar.

## Clusterização

Eu padronizei as 12 variáveis de pressão, temperatura, ponto de orvalho e umidade. Depois reduzi para 3 componentes com PCA, que guardam 97,8% da variação dos dados. Só então escolhi o número de grupos.

![Cotovelo e silhueta média para k de 2 a 20](figuras/escolha_do_k.png)

Eu escolhi k = 6. Com 2, 3 ou 4 grupos a silhueta é maior, mas são poucos grupos para descrever o tempo. De k = 5 em diante, a maior é a de k = 6 (0,27), que também está na região do cotovelo. O valor é baixo porque o tempo muda aos poucos e os grupos se misturam. Por isso eu uso os grupos para descrever o tempo, e não como uma divisão fixa. O próximo gráfico mostra o tamanho e a silhueta de cada grupo. Nele, a média de k = 6 aparece como 0,26, porque usei outra amostra de horas.

![Silhueta por cluster para k igual a 2, 4, 6 e 8](figuras/silhueta_por_cluster.png)

Eu comparei dois algoritmos. O K-Means agrupa todas as horas. O HDBSCAN achou 3 grupos e marcou 77% das horas como ruído. Com o mesmo número de grupos e nas mesmas horas, os dois têm silhueta parecida (0,44 no HDBSCAN e 0,46 no K-Means). Como eu queria descrever todas as horas, segui com o K-Means.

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

Eu treinei os dois modelos com 2018 a 2020 e testei em 2021, um ano que eles nunca viram. A base do Recife vai até 12 de novembro de 2021, então o teste não tem o fim do ano. Na Regressão Logística, eu padronizei as variáveis. Também testei os dois com e sem balanceamento, e sem balanceamento foi um pouco melhor.

| No teste (2021) | Regressão Logística | Random Forest | Regra simples | Regra calibrada |
|---|---|---|---|---|
| PR-AUC (qualidade geral para classe rara) | 0,35 | **0,38** | 0,31 | 0,31 |
| Recall (chuvas que foram avisadas) | **82%** | 70% | 39% | 62% |
| Precisão (alertas que estavam certos) | 13% | 21% | **41%** | 22% |
| F2 (dá mais peso a não perder chuva) | 0,39 | **0,47** | 0,40 | 0,45 |
| PR-AUC no treino | 0,24 | 0,31 | | |
| PR-AUC na validação cruzada | 0,24 | 0,24 | | |

As regras não usam modelo. A simples avisa quando já choveu 5 mm ou mais nas últimas 3 horas. A calibrada usa 1,2 mm, o valor com maior F2 na validação. Na PR-AUC, os dois modelos foram melhores que as regras. No F2, a diferença do Random Forest para a regra calibrada é pequena e pode ser acaso, e a Regressão Logística ficou atrás das duas regras.

Os dois modelos foram melhores no teste do que na validação. Acho que é porque 2021 teve mais chuva desse tipo.

Eu notei sinal de overfitting no Random Forest, porque ele vai melhor no treino do que na validação. A Regressão Logística ficou igual nas duas etapas.

### O modelo avisa antes de a chuva começar?

Aqui, "chuva avisada" é uma hora antes de chuva relevante em que o alerta tocou.

| O que tinha chovido nas 3 horas anteriores | Horas com chuva relevante | Chuvas avisadas (Regressão Logística e Random Forest) | Alarme falso (Regressão Logística e Random Forest) |
|---|---|---|---|
| Nada | 81 | 43% e 10% | 16% e 1% |
| Menos de 5 mm | 134 | 87% e 78% | 63% e 46% |
| 5 mm ou mais | 139 | 99% e 99% | 97% e 96% |

Esse é o maior limite do trabalho. Depois de uma chuva maior, o alerta toca quase sempre, por isso quase nenhuma chuva escapa. Já o começo da chuva quase não é avisado, principalmente no Random Forest.

### SHAP: o que pesa na previsão

![Participação de cada variável na previsão dos dois modelos](figuras/shap_comparacao.png)

O gráfico usa escalas diferentes para cada modelo, então ele mostra mais a ordem do que o tamanho. Para comparar com a mesma régua, eu embaralhei cada grupo de medições e vi quanto a PR-AUC caía. A chuva recente foi a que mais pesou nos dois. O Random Forest depende principalmente dela, e a Regressão Logística também usa bastante a umidade e o ponto de orvalho. No notebook, eu também explico uma chuva que os modelos avisaram e uma que eles perderam.

### Justiça no Recife: o modelo avisa igual em todas as épocas?

![Recall por estação do ano e por período do dia](figuras/justica_recall.png)

A base não tem dados de pessoas, então eu comparei as estações do ano e os períodos do dia. As linhas pretas mostram a margem de erro de 95%. Quando eu usei um limiar para cada estação, a distância entre a chuvosa e a seca caiu de 34 para 6 pontos na Regressão Logística e de 31 para 13 no Random Forest. Em troca, os alarmes falsos na seca subiram de 11% para 28% na Regressão Logística e de 7% para 12% no Random Forest. Na seca, menos chuvas vêm depois de horas em que já estava chovendo (59% contra 81%), e isso ajuda a explicar a diferença.

### Justiça no Brasil: o modelo avisa igual em todas as regiões?

![Recall e alarme falso por região do Brasil](figuras/justica_regioes.png)

Não avisa. O Centro-Oeste é a região com menos avisos. Quando já estava chovendo, o Random Forest avisa entre 83% e 87% das chuvas em todas as regiões. Só que, no Centro-Oeste, 55% das chuvas vêm sem chuva nas 3 horas anteriores, e aí ele quase não avisa.

As capitais também são diferentes dentro da mesma região. No Random Forest, Cuiabá tem o menor recall (18%), e as outras três capitais do Centro-Oeste ficam entre 43% e 45%. No Norte, Belém tem 72% de recall e 25% de alarme falso. Manaus e Palmas têm perto de 38% de recall e menos de 10% de alarme falso. Então a região não explica tudo.

Com um limiar para cada região, o Random Forest passou a avisar entre 54% e 63% das chuvas em todas elas, e os alarmes falsos no Centro-Oeste subiram de 5% para 10%. Entre as capitais, a distância quase não mudou, de 54 para 51 pontos.

## Limitações

- Eu usei uma estação só por cidade, e ela não representa todos os bairros nem a região inteira.
- No Norte, só 3 das 7 capitais tinham dados para o teste de 2021. Com 2 a 4 capitais por região, eu não posso dizer que o resultado vale para a região inteira.
- Os modelos erram a maioria dos alertas. Você deve usar a previsão como apoio, e nunca no lugar de um aviso oficial.
- A base tem só 107 horas de chuva forte, então eu leio essas porcentagens com cuidado.

## Organização do código

```
dados/             bases do INMET, dicionário de dados e o programa que junta as capitais
notebooks/
  01_eda.ipynb                análise exploratória
  02_clusterizacao.ipynb      PCA, K-Means e HDBSCAN
  03_classificacao.ipynb      modelos, SHAP e justiça
  04_justica_regioes.ipynb    comparação entre as regiões do Brasil
  preparo.py                  leitura dos dados e criação das variáveis
painel/
  app.py                      painel em Dash
  preparar.py                 salva os modelos e os dados que o painel usa
  dados/                      modelos treinados e resultados prontos
figuras/           gráficos e telas usados nesta página
render.yaml        configuração para publicar o painel
requirements.txt   bibliotecas e versões
```

## Como executar

Eu usei o Python 3.12. No Windows, rode:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks
```

Para abrir o painel no seu computador, rode o comando e entre em http://localhost:8050:

```powershell
python painel/app.py
```

## Artigo

Você encontra o texto completo no [artigo do trabalho](https://docs.google.com/document/d/1a1lcAwiOFRxLpirj3x_f81OGIOIxEWxc2lwt1PJtedU/edit?usp=sharing).
