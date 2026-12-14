# TinyFit: escolhendo o microcontrolador para um modelo TinyML treinado antes de ter a placa

*(Versão em português do README. A versão principal, em inglês, está em `README.md`.)*

Material do artigo *"Pre-Deployment Microcontroller Selection for Trained TinyML Models Using Runtime-Aware Memory and Operator-Level Latency Estimation"*, de Gustavo Moreira da Silva (PPGEE/Unisinos) e Rodrigo da Rosa Righi (PPGCA/Unisinos), submetido à revista Computers and Electrical Engineering (Elsevier).

Este repositório reúne a versão final do projeto: o manuscrito, os modelos, o código, os firmwares e os resultados medidos na placa NUCLEO-F411RE (STM32F411RET6, 100 MHz). Arquivos de execuções que falharam ou foram substituídas não estão aqui (veja a seção "O que ficou de fora").

*English summary:* TinyFit maps trained TinyML models to candidate MCUs before the board is chosen, combining INT8 conversion, runtime-aware memory estimates, a firmware reserve, an accuracy requirement and a latency deadline. This repository holds the manuscript, models, code, firmware and all board measurements (X-CUBE-AI 8.1 and TensorFlow Lite Micro on an STM32F411).

## Estrutura

```
02_Modelos/
  varredura_11_modelos/         5 MLPs, 5 CNNs 1D e a CNN Deep, INT8 (.tflite), semente 0
  gru/                          GRU original (128x1) e reformuladas (16x8, 8x16), .tflite INT8 e .h5 float
03_Codigo/
  01_treino_modelos_base/       Notebook de treino, conversão INT8 e avaliação (5 sementes)
  02_gru/                       Experimento da GRU: reformulação, desenrolamento e GRU explícita
  03_analise_latencia_memoria/  Leitura dos relatórios, modelo de latência por operador (LOMO), leitura dos .map
  04_figuras_artigo/            Gera as figuras runtimes.pdf e map.pdf do artigo
  05_scripts_placa_windows/     .bat/.ps1 usados no Windows: analyze em lote, jitter, coleta serial do TFLM
  06_firmware_tflm/             Firmware bare-metal de benchmark do TFLM (fonte, modelos em C e binários)
  07_projeto_cubemx_xcubeai/    Projeto CubeMX (.ioc) e os arquivos de código ajustados à mão
04_Resultados/
  01_memoria_estimada_analyze/  Relatórios "analyze" do X-CUBE-AI por série (C0, G0, L4, F4, H7)
  02_memoria_verificada_map/    Arquivos .map dos firmwares e a comparação estimado x real
  03_latencia_xcubeai/          Validate on target (11 modelos), CSVs de latência e do modelo por operador
  04_jitter_100_amostras/       Validate com 100 amostras por modelo
  05_runtime_por_nucleo/        Analyze para Cortex-M0+ (G0, C0) e Cortex-M4 (F4), com as tabelas por núcleo
  06_tflm/                      Saídas seriais do TFLM (CMSIS-NN e referência) com perfil por operador
  07_gru/                       Relatórios da GRU no X-CUBE-AI e no TFLM, resumo e acurácias
  08_niveis/                    Acurácia por nível (L0-L4) e da varredura em L0
```

## Onde está cada resultado do artigo

| No artigo | Arquivos |
|---|---|
| Tabela 4, Fig. 8 (memória estimada, varredura) | `04_Resultados/01_memoria_estimada_analyze/`, `03_Codigo/04_figuras_artigo/figs_resultados.py` |
| Tabela 5 (memória verificada) | `04_Resultados/02_memoria_verificada_map/` |
| Fig. 9, Tabelas 6–7 (latência e LOMO) | `04_Resultados/03_latencia_xcubeai/`, `03_Codigo/03_analise_latencia_memoria/` |
| Estabilidade da latência (jitter) | `04_Resultados/04_jitter_100_amostras/` |
| Tabela 8, Fig. 10 (acurácia por nível L0–L4 e varredura em L0) | `03_Codigo/01_treino_modelos_base/niveis_L0_L4.py`, `04_Resultados/08_niveis/`, `04_Resultados/07_gru/gru_results.json`, `figs_resultados.py` |
| Tabela 9 (runtime por núcleo) | `04_Resultados/05_runtime_por_nucleo/` |
| Fig. 11, Tabela 10 (TFLM) | `04_Resultados/06_tflm/`, `03_Codigo/06_firmware_tflm/`, `figs_journal.py` |
| Tabela 11 (GRU) | `04_Resultados/07_gru/`, `02_Modelos/gru/`, `03_Codigo/02_gru/` |
| Fig. 12 (mapa de viabilidade) | `03_Codigo/04_figuras_artigo/figs_journal.py` |

## Como reproduzir

**Ambiente Python** (testado com Python 3.13): `pip install -r requirements.txt`. A GRU usa a API Keras 2 (`tf_keras`). Os scripts definem `TF_USE_LEGACY_KERAS=1` por conta própria.

1. **Modelos base:** rode o notebook `03_Codigo/01_treino_modelos_base/pipeline_tinyml_reprodutivel.ipynb` (Colab ou local).
2. **GRU:** em `03_Codigo/02_gru/`, rode `gru_exp.py` (acurácias por nível e semente), depois `manual.py` (GRU explícita aceita pelo X-CUBE-AI), `gru_batch1.py` (versões desenroladas com batch 1) e `gru_export_h5.py` (modelos .h5). As saídas vão para `out/`.
3. **Memória estimada:** no Windows, com o X-CUBE-AI 8.1.0 instalado, coloque `rodar_analyze.bat` ao lado de uma pasta `modelos/` com os .tflite e execute.
4. **Latência e jitter:** grave na placa o firmware de validação gerado pelo CubeMX (`07_projeto_cubemx_xcubeai/`) e rode o Validate on target. Para o jitter, use `rodar_jitter.bat`. Ajuste a porta COM dentro do script.
5. **Modelo de latência:** em `03_Codigo/03_analise_latencia_memoria/`, rode `python parse.py` e depois `python model.py` (gera `summary.csv`, `layers.csv` e `model_results.json`). Por fim, rode `python fig.py`.
6. **TFLM:** grave um dos binários de `06_firmware_tflm/bin/` (ex.: com o STM32CubeProgrammer, no endereço 0x08000000) e capture a serial com `coletar_tflm.bat`. Para compilar do zero, siga o cabeçalho do `Makefile.txt`: ele lista os pré-requisitos (toolchain, TFLM, árvore de cabeçalhos, `cmsis_device_f4`), todas as opções e a receita de cada binário. O arquivo tem extensão .txt porque o Windows bloqueou a cópia de um arquivo sem extensão; use `make -f Makefile.txt ...` ou renomeie para `Makefile`.

## Documentação do código

Todo arquivo de código começa com um cabeçalho em português que explica o que ele faz, as entradas, as saídas, como rodar e o que mudar para reaproveitá-lo. Funções e trechos não óbvios têm comentários próprios. As funções dos scripts Python ficam separadas da execução (`if __name__ == "__main__"`), então podem ser importadas por outros scripts.

Depois de comentar, conferi que nada mudou no comportamento:
- `parse.py` e `model.py` geram `summary.csv`, `layers.csv` e `model_results.json` idênticos aos de `04_Resultados`;
- `gru_batch1.py` e `manual.py` geram `.tflite` idênticos, byte a byte, aos de `02_Modelos/gru`;
- `figs_journal.py` gera figuras idênticas às do artigo;
- o firmware da GRU recompilado é idêntico, byte a byte, a `bin/tinyfit_tflm_gru_cmsis_nn.bin`.

## Observações importantes

- **Ativações no projeto CubeMX:** o código que o CubeMX gera para a GRU deixa o buffer de ativações nulo, e o Validate falha com "Invalid firmware". O arquivo `app_x-cube-ai_corrigido.c` contém a correção (buffer estático `pool0`). Aplique-a de novo sempre que regenerar o código no CubeMX.
- **Platform Settings:** a serial da NUCLEO-F411RE é a USART2 (PA2/PA3, 115200 baud).
- **Os dois `main` do projeto CubeMX:** `main_validation.c` serve para o modo Validation. `main_application_template_cnn_deep.c` gera o firmware mínimo da CNN Deep, usado para o `.map` "minimal".
- **Binários `_prof`:** os dois binários do TFLM incluem o perfil por operador. Foram eles que geraram `resultado_tflm_*_prof.txt`. Eles foram compilados antes dos últimos ajustes no `main.cc` (opção da GRU e perfil com até 400 operadores). Por isso, recompilar hoje gera um binário 44 bytes menor, que não é idêntico ao original.

## O que ficou de fora (e por quê)

- **Primeiras capturas seriais do TFLM** (`resultado_tflm_cmsis_nn.txt`, `resultado_tflm_reference.txt`): na primeira, linhas se perderam; na outra, saídas de dois firmwares se misturaram porque a placa foi regravada durante a coleta. As duas foram refeitas e as válidas são as `_prof`.
- **Primeiros binários do TFLM** (sem o atraso entre linhas): substituídos pelos binários `_prof`.
- **Relatórios de validação de 22/11** (`mlp_validate_report.txt`, `cnn_validate_report.txt`): testes iniciais, substituídos pelas validações dos 11 modelos de 24/11.
- **Ferramentas de diagnóstico:** `ler_serial.*` e `saida_serial.txt`, usados para achar o erro do buffer de ativações; `analyze_alvos.bat`, versão anterior do `rodar_analyze.bat`.
- **Arquivos que podem ser regenerados:**
  - workspaces do X-CUBE-AI (`ws/`, `jitter/ws/`) e cópias `_console.txt`;
  - CSVs de entrada e saída do validate;
  - variantes intermediárias da GRU (32x4 e versões sem batch 1);
  - `relatorios.zip`, que duplicava a pasta de relatórios;
  - ambiente virtual Python.
- **Scripts do TCC** (`tcc_tinyml/`): versão anterior, substituída pelo notebook reprodutível.
- **Material do SAC 2027** (submissão e pôster): o pôster foi retirado. Esses arquivos ficam na pasta do mestrado, não neste repositório.

## Pendências conhecidas

- O experimento dos níveis L0–L4 e da varredura em L0 foi refeito em 14/12/2026 com `niveis_L0_L4.py` (resultados em `04_Resultados/08_niveis/`). O relatório analyze do `cnn_4_8` para o Cortex-M4, que tinha sido sobrescrito por uma análise stm32g0, foi refeito na mesma data.
- Ainda faltam medição de energia, dados reais de vibração e a análise do Cortex-M7 (STM32H7). 
- Licença: código sob MIT (`LICENSE`); modelos e resultados sob CC BY 4.0 (`LICENSE-DATA.md`).

## Contato

Gustavo Moreira da Silva — gustavoms@unisinos.br
