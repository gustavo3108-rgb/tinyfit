"""
TinyFit - Passo 1 da análise de latência: lê os relatórios do Validate on target.

Entrada
-------
Os 11 arquivos `<modelo>_validate_report.txt` gerados pelo X-CUBE-AI 8.1
(Validate on target, NUCLEO-F411RE a 100 MHz), que ficam em
04_Resultados/03_latencia_xcubeai/validate_reports_10_amostras/.
Outra pasta pode ser passada como argumento:

    python parse.py                      # usa a pasta padrão acima
    python parse.py C:\\caminho\\reports   # usa outra pasta

Saídas (gravadas na pasta atual)
--------------------------------
summary.csv  uma linha por modelo: parâmetros, MACC, pesos e ativações (bytes),
             latência média/mín/máx/desvio (ms), ciclos por inferência,
             ciclos/MACC, acurácia cruzada com o modelo de referência,
             número de amostras, se a serial estava conectada e o ID do chip.
layers.csv   uma linha por camada executada (c_id): nome e tipo da camada,
             MACC, ciclos e tempo medidos. É a entrada do modelo de latência
             por operador (model.py).

Como os relatórios são lidos
----------------------------
Por expressões regulares sobre o texto. Se a versão do X-CUBE-AI mudar o
formato, ajuste os padrões abaixo. Cada `re.search` está comentado com o
trecho do relatório que ele procura.
"""
import os
import re
import sys
import csv

# Pasta com os relatórios: argumento da linha de comando ou o padrão do repositório
DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "04_Resultados", "03_latencia_xcubeai", "validate_reports_10_amostras")
D = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

# Modelos da varredura de tamanho (nomes = <família>_<filtros/neurônios camada 1>_<camada 2>)
names = ["mlp_16_8", "mlp_32_16", "mlp_64_32", "mlp_128_64", "mlp_256_128",
         "cnn_4_8", "cnn_8_16", "cnn_16_32", "cnn_32_64", "cnn_64_128", "cnn_deep"]


def to_int(s):
    """'1,234,567' -> 1234567 (o relatório usa vírgula como separador de milhar)."""
    return int(s.replace(",", ""))


summ = []     # linhas de summary.csv
layers = []   # linhas de layers.csv
for n in names:
    # Os relatórios são gravados pelo Windows em cp1252
    t = open(f"{D}/{n}_validate_report.txt", encoding="cp1252", errors="replace").read()
    g = lambda p: re.search(p, t)

    serial = bool(g(r"SERIAL:COM\d+:\d+:connected"))             # "SERIAL:COM7:115200:connected"
    dev = g(r"device\s+:\s+(0x\w+)").group(1)                    # "device : 0x431 ..." (STM32F411)
    # "duration : 0.412ms by sample (0.411/0.413/0.001)"  -> média (mín/máx/desvio)
    dur = g(r"duration\s+:\s+([\d.]+)ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)")
    # MACC total: linha "macc : N" logo antes de "cycles/MACC"
    mac = int(g(r"cycles/MACC\s+:\s+([\d.]+)") and g(r"macc\s+:\s+(\d+)\s*\n\s*cycles").group(1))
    cpm = float(g(r"cycles/MACC\s+:\s+([\d.]+)").group(1))       # "cycles/MACC : 3.78"
    cyc = to_int(g(r"counter\s+:\s+\[([\d,]+)\]").group(1))      # "counter : [41,234]" ciclos/inferência
    par = to_int(g(r"params #\s+:\s+([\d,]+)").group(1))         # "params # : 10,754 items ..."
    w = to_int(g(r"weights \(ro\)\s+:\s+([\d,]+) B").group(1))   # "weights (ro) : 10,696 B"
    a = to_int(g(r"activations \(rw\)\s+:\s+([\d,]+) B").group(1))  # "activations (rw) : 1,088 B"
    acc = g(r"acc=([\d.]+)%").group(1)                           # acurácia cruzada C x referência
    ns = int(g(r"nb sample\(s\)\s+:\s+(\d+)").group(1))          # amostras usadas no validate
    summ.append(dict(model=n, params=par, macc=mac, weights_B=w, act_B=a,
                     ms=float(dur.group(1)), ms_min=float(dur.group(2)),
                     ms_max=float(dur.group(3)), ms_std=float(dur.group(4)),
                     cycles=cyc, cyc_per_macc=cpm, xcross_acc=acc, samples=ns,
                     serial=serial, device=dev))

    # --- Tempo por nó: tabela "Inference time per node" até a linha "total" ---
    # Linha típica: "  0      1      Dense (0x104)     0.035   8.5%   [3,521]"
    blk = t[t.index("Inference time per node"):]
    blk = blk[:blk.index("total")]
    for m in re.finditer(r"^\s+(\d+)\s+(\d+)\s+(\w+) \(0x\w+\)\s+([\d.]+)\s+([\d.]+)%\s+\[\s*([\d,]+)\]",
                         blk, re.M):
        layers.append(dict(model=n, c_id=int(m.group(1)), type=m.group(3),
                           ms=float(m.group(4)), cycles=to_int(m.group(6))))

    # --- MACC por camada: tabela "C-Layers" (até "Setting validation") ---
    # Linha típica: "0   dense_1   2   dense   8256   ..." -> c_id, nome, tipo, MACC
    cl = t[t.index("C-Layers"):]
    cl = cl[:cl.index("Setting validation")]
    mm = {int(m.group(1)): (m.group(2), m.group(3), int(m.group(4)))
          for m in re.finditer(r"^(\d+)\s+(\S+)\s+\d+\s+(\w+)\s+(\d+)\s", cl, re.M)}
    for L in layers:
        if L["model"] == n and L["c_id"] in mm:
            L["name"], L["ltype"], L["macc"] = mm[L["c_id"]]

out = "."   # grava na pasta atual
with open(out + "/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0]))
    w.writeheader()
    w.writerows(summ)
with open(out + "/layers.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "c_id", "name", "type", "ltype", "macc", "cycles", "ms"])
    w.writeheader()
    w.writerows(layers)
for s in summ:
    print(s)
