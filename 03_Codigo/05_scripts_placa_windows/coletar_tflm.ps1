# =============================================================================
# TinyFit - coleta os resultados do benchmark TFLite Micro pela porta serial (v2)
#
# O firmware (03_Codigo/06_firmware_tflm) repete as medicoes em "rodadas":
#   BEGIN,...  ->  uma linha MODEL,... por modelo (+ linhas OP,... com perfil)  ->  END
# Este script espera uma rodada COMPLETA e valida cada linha com expressoes
# regulares. Se alguma linha chegar corrompida (caracteres perdidos na serial)
# ou faltar modelo, descarta a rodada e espera a proxima (ate 5 tentativas).
# A rodada boa e salva em resultado_tflm_<kernels>.txt, ao lado do script,
# onde <kernels> vem da propria linha BEGIN (ex.: cmsis_nn_prof).
#
# IMPORTANTE: nao grave outro firmware na placa enquanto a coleta roda. Uma
# rodada pode misturar saidas de dois firmwares.
#
# Uso (normalmente pelos .bat):
#   powershell -ExecutionPolicy Bypass -File coletar_tflm.ps1 -Com COM7 -Models 11
# Parametros:
#   -Com     porta serial da placa (Gerenciador de Dispositivos > Portas)
#   -Models  quantas linhas MODEL uma rodada completa deve ter (11 ou 3 para a GRU)
# =============================================================================
param([string]$Com = "COM7", [int]$Models = 11)
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 115200 8N1, igual ao firmware (board.c). Timeout de 2 min por linha.
$port = New-Object System.IO.Ports.SerialPort $Com, 115200, ([System.IO.Ports.Parity]::None), 8, ([System.IO.Ports.StopBits]::One)
$port.ReadTimeout = 120000
$port.NewLine = "`n"
try { $port.Open() } catch { Write-Host "Nao consegui abrir $Com. Feche o CubeIDE/CubeMX/terminais e tente de novo."; exit 1 }

# Formato exato das linhas validas (qualquer outra coisa invalida a rodada)
$reModel = '^MODEL,[a-z0-9_]+,model_bytes,\d+,arena_used,\d+,runs,\d+,mean_cyc,\d+,min_cyc,\d+,max_cyc,\d+,std_cyc,\d+,chk,-?\d+$'
$reOp    = '^OP,[a-z0-9_]+,\d+,[A-Z0-9_]+,\d+$'
$expectedModels = [int]$Models
Write-Host "Aguardando uma rodada completa (cerca de 10-40 s). NAO grave outro firmware ate aparecer 'Salvo'."
$tries = 0
while ($true) {
  $lines = @(); $started = $false; $ok = $true; $kern = "tflm"; $nModels = 0
  try {
    while ($true) {
      $l = $port.ReadLine().Trim()
      if (-not $started) {
        # ignora tudo ate o inicio de uma rodada; guarda o nome dos kernels
        if ($l -match '^BEGIN,pass,\d+,runtime,tflm,kernels,[a-z_]+,') {
          $started = $true; $lines += $l; $p = $l.Split(","); $kern = $p[[array]::IndexOf($p, "kernels") + 1]
          Write-Host $l
        }
        continue
      }
      if ($l -eq "END") { $lines += $l; break }
      if ($l -match $reModel) { $nModels++ }
      elseif (-not ($l -match $reOp)) { $ok = $false; Write-Host "  (linha corrompida, a rodada sera descartada) $l" }
      $lines += $l; Write-Host $l
    }
  } catch { Write-Host "Tempo esgotado sem receber dados. A placa esta com o firmware TFLM e ligada na $Com?"; $port.Close(); exit 1 }
  if ($ok -and $nModels -eq $expectedModels) { break }   # rodada completa e limpa
  $tries++
  Write-Host "Rodada incompleta ($nModels de $expectedModels modelos). Esperando a proxima... ($tries)"
  if ($tries -ge 5) { Write-Host "Desisti apos 5 tentativas."; $port.Close(); exit 1 }
}
$port.Close()
$out = Join-Path $dir ("resultado_tflm_" + $kern + ".txt")
$lines | Set-Content -Path $out -Encoding ASCII
Write-Host ""; Write-Host "Salvo em $out ($nModels modelos)"
