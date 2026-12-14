@echo off
REM ===========================================================================
REM TinyFit - captura a saida serial do benchmark TFLM das 3 GRUs.
REM Antes: grave 06_firmware_tflm\bin\tinyfit_tflm_gru_cmsis_nn.bin na placa.
REM -Models 3: a rodada so e aceita quando chegam as 3 linhas MODEL.
REM Resultado: resultado_tflm_gru_cmsis_nn.txt ao lado deste arquivo.
REM ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0coletar_tflm.ps1" -Com COM7 -Models 3
pause
