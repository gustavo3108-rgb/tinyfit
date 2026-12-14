# TinyFit: choosing the microcontroller for a trained TinyML model before buying the board

Data, models, code and firmware for the paper:

> G. Moreira da Silva and R. da Rosa Righi, *Pre-Deployment Microcontroller Selection for Trained TinyML Models Using Runtime-Aware Memory and Operator-Level Latency Estimation*, submitted to *Computers and Electrical Engineering* (Elsevier), 2026.

TinyFit maps trained TinyML models to candidate microcontrollers (MCUs) before the board is chosen. Its runtime-aware cost model accounts for the memory of the inference runtime (operator set, CPU core and graph size), and an operator-level latency model, calibrated once per runtime and core on a reference board, predicts the latency of models that were not measured. All measurements were taken on a NUCLEO-F411RE (STM32F411RET6, Cortex-M4, 100 MHz) with X-CUBE-AI 8.1 and TensorFlow Lite Micro.

Code comments and the detailed guide (`README_pt-BR.md`) are in Portuguese.

## Contents

```
02_Modelos/
  varredura_11_modelos/         5 MLPs, 5 1D CNNs and the Deep CNN, INT8 .tflite (seed 0)
  gru/                          original GRU (128x1) and reformulated GRUs, INT8 .tflite and float .h5
03_Codigo/
  01_treino_modelos_base/       training, INT8 conversion and evaluation notebook (5 seeds)
  02_gru/                       GRU reformulation, unrolling and explicitly built GRU
  03_analise_latencia_memoria/  report parsing, operator-level latency model (leave-one-model-out), linker-map parsing
  04_figuras_artigo/            scripts that draw the data figures of the paper
  05_scripts_placa_windows/     Windows batch/PowerShell scripts: batch analyze, jitter, TFLM serial capture
  06_firmware_tflm/             bare-metal TFLM benchmark firmware (source, models in C, binaries)
  07_projeto_cubemx_xcubeai/    STM32CubeMX project (.ioc) and hand-corrected source files
04_Resultados/
  01_memoria_estimada_analyze/  X-CUBE-AI analyze reports per series (C0, G0, L4, F4, H7)
  02_memoria_verificada_map/    linker maps and estimated-versus-verified comparison
  03_latencia_xcubeai/          validate-on-target reports (11 models), latency CSVs, latency-model results
  04_jitter_100_amostras/       validation with 100 inferences per model
  05_runtime_por_nucleo/        runtime size per CPU core (Cortex-M0+ and Cortex-M4)
  06_tflm/                      TFLM serial logs (CMSIS-NN and reference kernels) with per-operator profile
  07_gru/                       GRU reports on X-CUBE-AI and TFLM, summary and accuracies
  08_niveis/                    accuracy per workload level (L0-L4) and size sweep at L0
```

## Where each result of the paper comes from

| Paper | Files |
|---|---|
| Table 4, Fig. 8 (estimated memory, size sweep) | `04_Resultados/01_memoria_estimada_analyze/` (per-segment reports and `varredura_totais_stm32f4.csv`), `03_Codigo/04_figuras_artigo/figs_resultados.py` |
| Table 5 (verified memory) | `04_Resultados/02_memoria_verificada_map/` |
| Fig. 9, Tables 6–7 (latency, leave-one-model-out) | `04_Resultados/03_latencia_xcubeai/`, `03_Codigo/03_analise_latencia_memoria/` |
| Latency stability (jitter) | `04_Resultados/04_jitter_100_amostras/` |
| Table 8, Fig. 10 (accuracy, workload levels L0–L4, size sweep at L0) | `03_Codigo/01_treino_modelos_base/niveis_L0_L4.py`, `04_Resultados/08_niveis/`, `04_Resultados/07_gru/gru_results.json`, `figs_resultados.py` |
| Table 9 (runtime per CPU core) | `04_Resultados/05_runtime_por_nucleo/` |
| Fig. 11, Table 10 (TensorFlow Lite Micro) | `04_Resultados/06_tflm/`, `03_Codigo/06_firmware_tflm/`, `figs_journal.py` |
| Table 11 (GRU variants) | `04_Resultados/07_gru/`, `02_Modelos/gru/`, `03_Codigo/02_gru/` |
| Fig. 12 (feasibility map) | `03_Codigo/04_figuras_artigo/figs_journal.py` |

## Reproducing

Python 3.13: `pip install -r requirements.txt`. The step-by-step guide (training, X-CUBE-AI analysis and validation, latency model, TFLM firmware) is in `README_pt-BR.md`, section "Como reproduzir". The X-CUBE-AI steps need STM32CubeMX with X-CUBE-AI 8.1.0 on Windows and a NUCLEO-F411RE board.

All figures and tables of the paper can be regenerated from the files in this repository.

## License

Code: MIT (`LICENSE`). Models and measurement data: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

See `CITATION.cff`. Contact: Gustavo Moreira da Silva, gustavoms@unisinos.br.
