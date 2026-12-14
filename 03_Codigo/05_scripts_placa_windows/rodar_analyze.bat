@echo off
REM ===========================================================================
REM TinyFit - Estagio 4 (estimativa de memoria) em lote com o X-CUBE-AI 8.1.0
REM
REM O QUE FAZ
REM   Roda "stm32ai analyze" para cada modelo .tflite e serie STM32 e guarda o
REM   relatorio (Flash/RAM estimadas, MACC, runtime) de cada combinacao.
REM   Resultados do artigo: 04_Resultados\01_memoria_estimada_analyze\
REM     1) varredura de tamanho: os 11 modelos na serie stm32f4
REM     2) modelos base (mlp_64_32, cnn_16_32, cnn_deep) em stm32c0, g0, l4 e h7
REM
REM COMO USAR
REM   1. Crie uma pasta SEM ACENTOS e SEM ESPACOS (ex.: C:\Temp\tinyfit).
REM      O stm32ai falha com caminhos acentuados (ex.: C:\Users\Usuario com acento).
REM   2. Copie para ela este .bat e uma pasta "modelos" com os .tflite
REM      (02_Modelos\varredura_11_modelos\).
REM   3. Execute com duplo clique. Saidas, ao lado do script:
REM        relatorios\[serie]\[modelo]_analyze_report.txt   relatorio completo
REM        relatorios\[serie]\[modelo]_console.txt          saida do terminal
REM        ws\[serie]_[modelo]\                             arquivos temporarios (pode apagar)
REM
REM PARA ADAPTAR
REM   - Outra versao do X-CUBE-AI: ajuste STM32AI abaixo.
REM   - Outros modelos/series: edite as listas nos lacos "for".
REM   - Opcoes usadas: sem compressao de pesos (--compression none) e entradas/saidas
REM     alocadas dentro do buffer de ativacoes (--allocate-inputs/--allocate-outputs),
REM     iguais as do firmware usado na placa.
REM ===========================================================================
set "STM32AI=%USERPROFILE%\STM32Cube\Repository\Packs\STMicroelectronics\X-CUBE-AI\8.1.0\Utilities\windows\stm32ai.exe"
set "BASE=%~dp0."
if not exist "%BASE%\modelos\mlp_64_32.tflite" (echo Pasta modelos nao encontrada ao lado do script: %BASE% & pause & exit /b)
if not exist "%STM32AI%" (echo stm32ai.exe nao encontrado em %STM32AI% & pause & exit /b)

REM 1) Varredura de tamanho: todos os modelos na serie stm32f4
for %%M in (mlp_16_8 mlp_32_16 mlp_64_32 mlp_128_64 mlp_256_128 cnn_4_8 cnn_8_16 cnn_16_32 cnn_32_64 cnn_64_128 cnn_deep) do call :run %%M stm32f4

REM 2) Modelos base nas outras familias (analise real de cada serie, nao projecao)
for %%F in (stm32c0 stm32g0 stm32l4 stm32h7) do (
  for %%M in (mlp_64_32 cnn_16_32 cnn_deep) do call :run %%M %%F
)
echo.
echo Concluido. Relatorios em %BASE%\relatorios
pause
exit /b

REM ---------------------------------------------------------------------------
REM :run [modelo] [serie]  -  analisa um modelo para uma serie e mostra o resumo
REM ---------------------------------------------------------------------------
:run
if not exist "%BASE%\relatorios\%2" mkdir "%BASE%\relatorios\%2"
echo ===== %2 / %1 =====
"%STM32AI%" analyze --name %1 -m "%BASE%\modelos\%1.tflite" --type tflite --compression none --allocate-inputs --allocate-outputs --series %2 --output "%BASE%\relatorios\%2" --workspace "%BASE%\ws\%2_%1" > "%BASE%\relatorios\%2\%1_console.txt" 2>&1
REM mostra so as linhas de total (ou erros) do console
findstr /C:"Total Flash" /C:"Total Ram" /C:"ERROR" /C:"E0" "%BASE%\relatorios\%2\%1_console.txt"
exit /b
