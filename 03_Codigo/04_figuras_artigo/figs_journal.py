"""
TinyFit - Figuras 7 e 8 do artigo (runtimes.pdf e map.pdf).

runtimes.pdf (Figura 7)
  (a) latência medida dos 11 modelos na STM32F411 com X-CUBE-AI 8.1,
      TFLM + CMSIS-NN e TFLM com kernels de referência (escala log);
  (b) tempo por tipo de operador da cnn_32_64 no X-CUBE-AI e no TFLM + CMSIS-NN
      (mostra que o MEAN, ou global average pooling, pesa no TFLM).
  Fontes: 04_Resultados/06_tflm/latencia_xcubeai_vs_tflm.csv e tflm_por_operador.csv.
  Os ciclos por operador do X-CUBE-AI (dicionário `xc`) foram copiados do
  relatório de validação da cnn_32_64 (tabela "Inference time per node").

map.pdf (Figura 8)
  Mapa de viabilidade do TinyFit nos níveis L0 e L1 (alfa = 95%, rho = 20%):
  para cada modelo (linha) e MCU (coluna), a ocupação de Flash/RAM ou o motivo
  da exclusão. As células estão fixas em L0/L1 abaixo, a partir das Tabelas 5, 9 e 4
  do artigo. Para outro conjunto de MCUs, troque `mcus`, `rows` e as células.

Uso (de dentro desta pasta, para os caminhos relativos funcionarem):
    python figs_journal.py      -> grava runtimes.pdf e map.pdf aqui
Depois copie os PDFs para 01_Artigo/fonte/figures/.
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Estilo comum às figuras do artigo
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
BL = "#2a5d9f"; OR = "#c8611a"; GR = "#8a8a8a"

# =============================================================================
# Figura 7 - X-CUBE-AI x TFLM
# =============================================================================
L = list(csv.DictReader(open("../../04_Resultados/06_tflm/latencia_xcubeai_vs_tflm.csv")))
names = [r["model"] for r in L]
x = np.arange(len(names))
w = 0.27   # largura de cada barra (3 barras por modelo)
fig, ax = plt.subplots(1, 2, figsize=(5.15, 2.75), gridspec_kw={"width_ratios": [1.9, 1]})   # 5.15 in = text width

# (a) latência por modelo e runtime
ax[0].bar(x - w, [float(r["xcubeai_ms"]) for r in L], w, color=BL, label="X-CUBE-AI 8.1")
ax[0].bar(x, [float(r["tflm_cmsisnn_ms"]) for r in L], w, color=OR, label="TFLM + CMSIS-NN")
ax[0].bar(x + w, [float(r["tflm_reference_ms"]) for r in L], w, color=GR, label="TFLM reference")
ax[0].set_yscale("log")
ax[0].set_xticks(x)
ax[0].set_xticklabels(names, rotation=60, ha="right", fontsize=6.5)
ax[0].set_ylabel("Latency (ms, log)")
ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
ax[0].grid(axis="y", lw=0.4, color="#dddddd")
ax[0].set_title("(a) Measured latency, STM32F411", fontsize=8)

# (b) ciclos por tipo de operador na cnn_32_64
# X-CUBE-AI: ciclos por nó do relatório de validação, agrupados por tipo
xc = {"Conv": 217602 + 753900, "Pooling (max)": 106081, "GAP / MEAN": 145268,
      "Dense+softmax": 9499 + 1165 + 1110, "Reshape ops": 0}
# TFLM + CMSIS-NN: soma os ciclos medidos de cada operador (perfil do firmware)
O = [r for r in csv.DictReader(open("../../04_Resultados/06_tflm/tflm_por_operador.csv")) if r["model"] == "cnn_32_64"]
tf = {"Conv": 0, "Pooling (max)": 0, "GAP / MEAN": 0, "Dense+softmax": 0, "Reshape ops": 0}
grupo = {"CONV_2D": "Conv", "MAX_POOL_2D": "Pooling (max)", "MEAN": "GAP / MEAN",
         "FULLY_CONNECTED": "Dense+softmax", "SOFTMAX": "Dense+softmax"}   # o resto: EXPAND_DIMS, RESHAPE
for r in O:
    tf[grupo.get(r["op"], "Reshape ops")] += int(r["tflm_cmsis_cyc"])
cols = {"Conv": BL, "Pooling (max)": "#7b4fa0", "GAP / MEAN": OR, "Dense+softmax": "#3f8f4f", "Reshape ops": "#bdbdbd"}   # distinct hues
for i, (lab, d) in enumerate([("X-CUBE-AI", xc), ("TFLM\n+CMSIS-NN", tf)]):
    b = 0
    for k, v in d.items():    # barras empilhadas; ciclos / 1e5 = ms a 100 MHz
        ax[1].bar(i, v / 1e5, 0.55, bottom=b, color=cols[k], label=k if i == 1 else None,
                  edgecolor="white", lw=0.5)
        b += v / 1e5
ax[1].set_xticks([0, 1])
ax[1].set_xticklabels(["X-CUBE-AI", "TFLM +\nCMSIS-NN"], fontsize=7)
ax[1].set_ylabel("Time (ms)")
ax[1].set_title("(b) cnn_32_64 by operator", fontsize=8)
ax[1].set_ylim(0, 34)
ax[1].legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.0)
fig.tight_layout()
fig.savefig("runtimes.pdf")

# =============================================================================
# Figura 8 - mapa de viabilidade
# =============================================================================
# Colunas: MCU, núcleo e Flash/RAM em KiB
mcus = ["C011\nM0+\n32/6", "G031\nM0+\n64/8", "L432\nM4\n256/64", "F411\nM4\n512/128"]
rows = ["MLP", "1D CNN", "Deep CNN", "GRU 16\u00d78", "GRU 128\u00d71"]
# Cada célula = (estado, texto). Estados:
#   0 cabe (texto = maior ocupação entre Flash e RAM, já com a reserva rho)
#   1 não cabe (ocupação > 100%)      2 dominado (outro modelo cabe e é melhor)
#   3 insuficiente (acurácia < alfa)  4 n/d (modelo não implantável)
# "82%*": cabe só sem reserva (rho = 0); com rho = 20% passa do limite.
L0 = [[(1, "82%*"), (0, "41%"), (0, "10%"), (0, "5%")],
      [(1, "158%"), (1, "118%"), (0, "15%"), (0, "7%")],
      [(1, "209%"), (1, "157%"), (2, "dom."), (2, "dom.")],
      [(1, ">500%"), (1, ">500%"), (2, "dom."), (2, "dom.")],
      [(4, "n/d"), (4, "n/d"), (4, "n/d"), (4, "n/d")]]
L1 = [[(3, "< \u03b1")] * 4,
      [(1, "158%"), (1, "118%"), (0, "15%"), (0, "7%")],
      [(2, "dom.")] * 4,
      [(2, "dom.")] * 4,
      [(4, "n/d")] * 4]
cmap = ["#8fd19e", "#f28b82", "#ffd166", "#f2f2f2", "#9e9e9e"]   # cor de cada estado (fits, no-fit, dominated, insufficient, n/d)
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.75))   # 5.15 in = text width
for ax, M, t in zip(axs, [L0, L1], ["L0 (base workload)", "L1 (harder workload)"]):
    for i, row in enumerate(M):
        for j, (s, txt) in enumerate(row):
            # insuficiente: cinza claro com hachura leve, texto curto sem caixa (cabe na célula)
            ax.add_patch(plt.Rectangle((j, len(rows) - 1 - i), 0.96, 0.92, facecolor=cmap[s], edgecolor="#555555", lw=0.5))
            if s == 3:
                ax.add_patch(plt.Rectangle((j, len(rows) - 1 - i), 0.96, 0.92, facecolor="none", edgecolor="#b5b5b5", lw=0, hatch="////"))
            ax.text(j + 0.48, len(rows) - 1 - i + 0.46, txt, ha="center", va="center", fontsize=7, color="white" if s == 4 else "black",
                    bbox=dict(facecolor=cmap[s], edgecolor="none", pad=0.8) if s == 3 else None)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(rows))
    ax.set_xticks(np.arange(4) + 0.48)
    ax.set_xticklabels(mcus, fontsize=6.5)
    ax.set_yticks(np.arange(len(rows)) + 0.46)
    ax.set_yticklabels(rows[::-1], fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(t, fontsize=8)
from matplotlib.patches import Patch
handles = [Patch(facecolor=cmap[0], edgecolor="#555555", label="fits"), Patch(facecolor=cmap[1], edgecolor="#555555", label="no fit"),
           Patch(facecolor=cmap[2], edgecolor="#555555", label="dominated"), Patch(facecolor=cmap[3], edgecolor="#555555", hatch="////", label="insufficient accuracy (< \u03b1)"),
           Patch(facecolor=cmap[4], edgecolor="#555555", label="not deployable")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("map.pdf")
print("ok")
