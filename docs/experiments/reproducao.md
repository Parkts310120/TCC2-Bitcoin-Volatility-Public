# Ambiente computacional e reprodução

## Registro da execução acadêmica

A avaliação final foi realizada em CPU. O arquivo de custos registra arquitetura AMD64, plataforma `Windows-10-10.0.26200-SP0` e Python 3.11.9. Na auditoria pós-banca, a máquina que continha os artefatos originais reportou um AMD Ryzen 7 5700X, com oito núcleos e 16 processadores lógicos. O registro de execução identifica a arquitetura, sem o modelo nominal do processador. Os tempos descrevem essa execução.

| Pacote | Versão registrada |
|---|---:|
| arch | 8.0.0 |
| numpy | 2.4.6 |
| pandas | 3.0.6 |
| psutil | 7.2.2 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| torch | 2.14.1 |

As versões registradas constam do manifesto de seleção e do arquivo de custos. O `pyproject.toml` declara versões mínimas para a instalação. O registro histórico cobre os pacotes desta tabela.

## Dados e proveniência

Os candles BTCUSDT Spot vêm da [Binance Data Collection](https://data.binance.vision/?prefix=data/spot/monthly/klines/BTCUSDT/5m/). O índice Fear & Greed vem da [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/). A disponibilidade do FGI foi considerada na data de origem. No caminho sem timestamp histórico de publicação, o código concede disponibilidade a partir do dia seguinte.

O [manifesto de seleção anterior à abertura](2026-10-07-gate6-model-selection-manifest.json) registra SHA-256 dos 83 arquivos mensais, do treino, da validação e o compromisso do teste selado. Arquivos obtidos em outra coleta devem ser comparados com esses hashes antes de serem associados ao corpus histórico.

| Etapa | Linhas, sem cabeçalho |
|---|---:|
| Candles normalizados | 726.974 |
| Base diária válida com aquecimento | 2.508 |
| Base supervisionada elegível | 2.418 |
| Treino / validação / teste | 1.692 / 362 / 364 |
| Origens comuns na avaliação final | 358 |

O registro de [resultados finais](2026-10-07-gate6-final-results.md) identifica o manifesto pré-teste no commit `39eb12e29574b5c1bed230737e3b1a317a703897` e o runner `c13a8109fb11ee3a30f970c616029fde1f747a7e`. O resumo final, as métricas, as séries e os custos possuem hashes registrados no mesmo documento. Os CSVs históricos estão no conjunto de artefatos do host do experimento. O repositório disponibiliza o código e os registros textuais. A verificação dos CSVs depende de acesso a uma cópia autorizada dos artefatos.

## Conferir os resultados já produzidos

Em PowerShell, aponte para uma cópia de leitura dos arquivos históricos. Compare os hashes exibidos com o registro de resultados finais. A leitura do CSV de métricas preserva os arquivos do experimento.

```powershell
$finalOut = Read-Host 'Pasta dos artefatos finais arquivados'
Get-ChildItem -LiteralPath $finalOut -File | Get-FileHash -Algorithm SHA256
Import-Csv -LiteralPath (Join-Path $finalOut 'primary_metrics.csv') |
    Sort-Object { [double]$_.qlike } |
    Format-Table model,n,qlike,mse,rmse,mae
```

Para conferir o caso da Figura 5 no artigo, filtre `primary_predictions.csv` pelo dia-alvo `2025-10-10`. As séries comparadas usam `100 × sqrt(actual_variance)` e `100 × sqrt(prediction)` para o valor observado e as saídas dos modelos em percentual.

## Preparar a base em uma cópia isolada

Os comandos abaixo escrevem apenas novos artefatos de preparação e usam a interface de preparação incluída nesta cópia pública. A preparação exige acesso às fontes e um ambiente Python apropriado. O modo `tune` prepara as entradas de treino e validação e registra o compromisso do teste, sem materializá-lo nessa pasta. Compare os hashes gerados com o manifesto, pois conteúdos de origem, ambientes e serialização podem variar.

```powershell
git clone https://github.com/Parkts310120/TCC2-Bitcoin-Volatility-Public.git tcc2-repro
Set-Location tcc2-repro
py -3.11 -m venv .venv
$pythonTcc = '.\.venv\Scripts\python.exe'
& $pythonTcc -m pip install -e .
& $pythonTcc -m tcc2.gate5_pipeline tune --start-date 2020-01-01 --end-date 2026-09-30 --warmup-start 2019-11-01 --cache-dir .cache/binance --output-dir artifacts/repro-tuning
```

A instalação acima resolve versões compatíveis com os requisitos mínimos do projeto. Para aproximar o ambiente registrado, confira o Python efetivamente selecionado e as versões instaladas com `& $pythonTcc -m pip show arch numpy pandas psutil scikit-learn scipy torch`. Registre o ambiente usado junto com qualquer saída nova.

O runner histórico de avaliação final é `scripts/gate6_final.py`. Ele exige o commit e a referência remota da execução original e recusa a abertura de um conjunto já marcado. Nesta cópia pública, o runner é fornecido para inspeção do protocolo. Para conferir a execução de referência, use o manifesto, o recibo de abertura e os artefatos arquivados. Os comandos de preparação e inspeção acima independem de novo treinamento.
