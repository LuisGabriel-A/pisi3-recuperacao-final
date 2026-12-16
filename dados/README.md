# Dicionário de dados

As duas bases vêm do [INMET](https://portal.inmet.gov.br/dadoshistoricos). Cada linha é uma hora.

## inmet_a301_recife_2018_2021.csv

Estação A301, Recife. São 33.371 horas, de janeiro de 2018 a novembro de 2021. Os horários estão em UTC no arquivo, e o `preparo.py` converte para o horário do Recife (3 horas a menos).

| Coluna no arquivo | Nome nos notebooks | O que é | Unidade |
|---|---|---|---|
| datetime | datetime | Data e hora da medição | UTC |
| PRECIPITAÇÃO TOTAL, HORÁRIO (mm) | chuva_mm | Chuva somada na hora | mm |
| PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB) | pressao | Pressão na hora da medição | hPa (igual a mB) |
| PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (mB) | pressao_max | Maior pressão na hora anterior | hPa |
| PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (mB) | pressao_min | Menor pressão na hora anterior | hPa |
| TEMPERATURA DO AR - BULBO SECO, HORARIA (°C) | temp | Temperatura na hora da medição | °C |
| TEMPERATURA DO PONTO DE ORVALHO (°C) | orvalho | Temperatura em que o vapor do ar começa a virar água | °C |
| TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C) | temp_max | Maior temperatura na hora anterior | °C |
| TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C) | temp_min | Menor temperatura na hora anterior | °C |
| TEMPERATURA ORVALHO MAX. NA HORA ANT. (AUT) (°C) | orvalho_max | Maior ponto de orvalho na hora anterior | °C |
| TEMPERATURA ORVALHO MIN. NA HORA ANT. (AUT) (°C) | orvalho_min | Menor ponto de orvalho na hora anterior | °C |
| UMIDADE REL. MAX. NA HORA ANT. (AUT) (%) | umidade_max | Maior umidade na hora anterior | % |
| UMIDADE REL. MIN. NA HORA ANT. (AUT) (%) | umidade_min | Menor umidade na hora anterior | % |
| UMIDADE RELATIVA DO AR, HORARIA (%) | umidade | Umidade na hora da medição | % |
| VENTO, DIREÇÃO HORARIA (gr) (° (gr)) | vento_dir | Direção do vento | graus |
| VENTO, RAJADA MAXIMA (m/s) | rajada | Maior rajada | m/s |
| VENTO, VELOCIDADE HORARIA (m/s) | vento_vel | Velocidade do vento | m/s |
| ESTACAO | (não usada) | Nome da estação, sempre RECIFE | texto |

O vento falta em cerca de 35% das horas e só aparece na análise exploratória.

## inmet_capitais_2018_2021.csv.gz

Uma estação automática em cada uma das 27 capitais, de 2018 a 2021. São 770.189 horas, montadas por [preparar_capitais.py](preparar_capitais.py).

| Coluna | O que é | Unidade |
|---|---|---|
| datetime | Data e hora da medição | horário local da capital |
| capital | Nome da capital | texto |
| regiao | Norte, Nordeste, Centro-Oeste, Sudeste ou Sul | texto |
| chuva_mm | Chuva somada na hora | mm |
| pressao | Pressão na hora da medição | hPa |
| temp | Temperatura na hora da medição | °C |
| orvalho | Ponto de orvalho | °C |
| umidade | Umidade | % |

Célula vazia quer dizer que a estação não mediu ou que o valor era impossível.

## Variáveis criadas para a previsão

São montadas em [notebooks/preparo.py](../notebooks/preparo.py), na função `criar_variaveis`.

| Nome | O que é |
|---|---|
| chuva_3h e chuva_6h | Chuva somada nas últimas 3 e 6 horas |
| pressao_var_3h, temp_var_3h e umidade_var_3h | Quanto a medição mudou em 3 horas |
| hora_sen e hora_cos | Hora do dia em forma de círculo, para 23h ficar perto de 0h |
| mes_sen e mes_cos | Mês em forma de círculo, para dezembro ficar perto de janeiro |
| chuva_relevante | O que o modelo prevê: 1 se chover 5 mm ou mais nas próximas 3 horas, e 0 se não |
