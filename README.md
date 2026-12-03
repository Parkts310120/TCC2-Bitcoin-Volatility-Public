# TCC II — Modelagem da volatilidade realizada do Bitcoin

Trabalho de Conclusão de Curso em Ciência da Computação, Universidade Presbiteriana Mackenzie. João Paulo Matos Pereira Fortes e Gabriel Boock, sob orientação de Alberto Messias da Costa Souza.

O estudo comparou oito modelos na estimação da variância realizada diária do Bitcoin com horizonte de um dia. A avaliação usou dados históricos de BTCUSDT no mercado à vista da Binance, agregados a partir de candles de cinco minutos em UTC. Os resultados dizem respeito ao período, ao horizonte e ao protocolo avaliados. A defesa examinou quatro questões: desempenho fora da amostra, estabilidade entre regimes, contribuição de atributos adicionais e relação entre capacidade e custo.

## Dados e protocolo

- Cada dia válido contém 288 candles. A variância realizada do dia é a soma dos quadrados dos retornos logarítmicos de cinco minutos. O alvo é a variância realizada de d+1, com entradas disponíveis até o fechamento de d.

- 83 arquivos mensais de novembro de 2019 a setembro de 2026, incluindo o período de aquecimento. A amostra principal vai de 1º de janeiro de 2020 a 30 de setembro de 2026 na base de mercado. A última origem supervisionada é 29 de setembro de 2026.
- 726.974 candles na base normalizada, 2.508 linhas diárias válidas incluindo aquecimento e 2.418 origens elegíveis. O particionamento cronológico destinou 1.692 origens ao treino (01/01/2020 a 02/10/2024), 362 à validação (03/10/2024 a 30/09/2025) e 364 ao teste final (01/10/2025 a 29/09/2026). O manifesto e o código da avaliação foram congelados antes da abertura do teste, cujo SHA-256 foi conferido.
- A comparação final usa 358 origens comuns de 7 de outubro de 2025 a 29 de setembro de 2026. A métrica principal é a QLIKE na escala de variância, com valores menores indicando menor perda. MSE, RMSE e MAE são calculadas na escala de volatilidade realizada, raiz quadrada da variância realizada.
- A busca avaliou 24 configurações por família em I1_MARKET, usando somente a validação para selecionar arquiteturas. As duas redes selecionadas usam sete dias de entrada, 64 unidades ocultas e dropout 0,0. A LSTM tem uma camada e 18.753 parâmetros, com QLIKE de validação de 0,193961. A GRU tem duas camadas e 39.041 parâmetros, com QLIKE de validação de 0,206996. As estimativas principais são médias de três execuções com seeds 17, 42 e 73.
- Os conjuntos de informação são aninhados. I0_VOL reúne três atributos de volatilidade, I1_MARKET soma quatro atributos de mercado e I2_MARKET_FGI acrescenta o Fear & Greed Index defasado, usado como indicador indireto de estado de mercado e sentimento.

## Resultados do teste final

| Modelo | QLIKE | MSE | RMSE | MAE |
|---|---:|---:|---:|---:|
| LSTM | 0,192226 | 0,00005791 | 0,007610 | 0,004931 |
| GRU | 0,196299 | 0,00005354 | 0,007317 | 0,004553 |
| Linear SVR | 0,299975 | 0,00008399 | 0,009165 | 0,006204 |
| Ridge | 0,305808 | 0,00008602 | 0,009275 | 0,006271 |
| GARCH | 0,328342 | 0,00010688 | 0,010338 | 0,007546 |
| EGARCH | 0,334617 | 0,00010566 | 0,010279 | 0,007908 |
| HAR-RV | 0,404729 | 0,00013343 | 0,011551 | 0,009418 |
| Persistência | 0,471680 | 0,00009805 | 0,009902 | 0,006394 |

A LSTM teve a menor QLIKE agregada e a GRU obteve os menores MSE, RMSE e MAE. O teste de Diebold–Mariano, com correção de Holm em 28 comparações, indicou que a diferença entre LSTM e GRU não foi estatisticamente significativa (p ajustado de 0,978673). O EGARCH apresentou a menor QLIKE no grupo de alta volatilidade, uma análise descritiva com 41 origens. O conjunto I1 apresentou a menor QLIKE na ablação das duas redes. A inclusão do FGI em I2 aumentou a perda observada. A avaliação controlada de capacidade da LSTM apresentou ganhos não monotônicos na validação. No episódio de 10/10/2025, a volatilidade realizada foi de 10,09%, com estimativas de 2,24% pela LSTM e 2,05% pela GRU. O estudo oferece base para investigar risco-retorno. A aplicação operacional ainda requer validação.

## Código e materiais

- [Ambiente computacional e reprodução](docs/experiments/reproducao.md)
- [Registro dos resultados finais, protocolo e hashes](docs/experiments/2026-10-07-gate6-final-results.md)
- [Manifesto de seleção congelado na validação](docs/experiments/2026-10-07-gate6-model-selection-manifest.json)
- [Gráficos da apresentação da defesa](docs/figuras-defesa/README.md)

A preparação dos dados está em `src/tcc2/gate5_pipeline.py`. A seleção e a avaliação final usam `scripts/gate6_tune.py` e `scripts/gate6_final.py`. Este repositório reúne o código científico, a documentação e os gráficos revisados para divulgação.
