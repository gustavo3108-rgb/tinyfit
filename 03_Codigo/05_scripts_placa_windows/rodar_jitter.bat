@echo off
REM ===========================================================================
REM TinyFit - jitter de latencia: valida cada modelo NA PLACA com 100 amostras
REM (X-CUBE-AI 8.1.0, Validate on target via linha de comando). Secao 6.7 do artigo.
REM
REM REQUISITOS
REM   - NUCLEO-F411RE gravada com o firmware de VALIDACAO do CubeMX contendo as
REM     11 redes (projeto 07_projeto_cubemx_xcubeai, main_validation.c),
REM     ligada na porta COM indicada abaixo (veja no Gerenciador de Dispositivos:
REM     "STMicroelectronics STLink Virtual COM Port").
REM   - Feche CubeMX/CubeIDE/terminais seriais (a porta precisa estar livre).
REM
REM CONFIGURACAO (edite as variaveis abaixo)
REM   MOD  pasta com os .tflite (02_Modelos\varredura_11_modelos), caminho SEM acentos
REM   OUT  onde gravar os relatorios ([modelo]_validate_report.txt e _console.txt)
REM   WS   pasta temporaria do stm32ai (pode apagar depois)
REM   COM  porta serial da placa
REM   N    amostras por modelo (--batch-size). Cada amostra e uma inferencia
REM        cronometrada na placa; o relatorio traz media/min/max/desvio.
REM
REM SAIDA
REM   OUT\[modelo]_validate_report.txt  (no artigo: 04_Resultados\04_jitter_100_amostras\)
REM ===========================================================================
setlocal
set "STM32AI=%USERPROFILE%\STM32Cube\Repository\Packs\STMicroelectronics\X-CUBE-AI\8.1.0\Utilities\windows\stm32ai.exe"
set "MOD=C:\tinyml\tinyfit\modelos"
set "OUT=C:\tinyml\tinyfit\jitter\out"
set "WS=C:\tinyml\tinyfit\jitter\ws"
set "COM=COM7"
set "N=100"

if not exist "%STM32AI%" (
  echo Nao encontrei o stm32ai 8.1.0 em:
  echo   %STM32AI%
  pause
  exit /b 1
)
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%WS%" mkdir "%WS%"

REM Um "validate --mode stm32" por modelo. O firmware de validacao ja contem as
REM 11 redes; --name escolhe qual delas a placa executa.
for %%M in (mlp_16_8 mlp_32_16 mlp_64_32 mlp_128_64 mlp_256_128 cnn_4_8 cnn_8_16 cnn_16_32 cnn_32_64 cnn_64_128 cnn_deep) do (
  echo.
  echo ===== %%M =====
  "%STM32AI%" validate --name %%M -m "%MOD%\%%M.tflite" --type tflite --compression none ^
     --mode stm32 --desc %COM%:115200 --batch-size %N% ^
     --allocate-inputs --allocate-outputs ^
     --workspace "%WS%" --output "%OUT%" > "%OUT%\%%M_console.txt" 2>&1
  if errorlevel 1 (echo   ERRO - veja %OUT%\%%M_console.txt) else (echo   ok)
)
echo.
echo Terminado. Relatorios em %OUT%
pause
