@echo off
REM ===========================================================================
REM TinyFit - captura a saida serial do benchmark TFLM (11 modelos).
REM Antes: grave na placa um binario de 06_firmware_tflm\bin\ (ex.: tinyfit_tflm_cmsis_nn_prof.bin)
REM e feche qualquer programa que esteja usando a porta. Ajuste -Com se a placa nao estiver na COM7.
REM Resultado: resultado_tflm_[kernels].txt ao lado deste arquivo. Detalhes em coletar_tflm.ps1.
REM ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0coletar_tflm.ps1" -Com COM7
pause
