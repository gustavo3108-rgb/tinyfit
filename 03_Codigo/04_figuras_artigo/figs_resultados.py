"""
TinyFit - Figuras de resultados redesenhadas para a largura do periódico
(difficulty.pdf, memory.pdf e sweep.pdf).

difficulty.pdf  acurácia de teste dos modelos base por nível de dificuldade (L0-L4)
memory.pdf      Flash e RAM estimadas dos modelos base, separadas em parte do modelo
                e parte do runtime (Cortex-M4, X-CUBE-AI 8.1)
sweep.pdf       Flash e RAM totais (runtime-aware) x número de parâmetros nas
                varreduras de MLP e CNN 1D

De onde vêm os números
  - Acurácia por nível: 04_Resultados/08_niveis/niveis_resumo.csv (script
    03_Codigo/01_treino_modelos_base/niveis_L0_L4.py).
  - memory.pdf: Tabela de memória estimada do artigo (relatórios analyze do X-CUBE-AI).
  - Varredura: totais de Flash/RAM dos relatórios analyze de cada modelo (tabela
    "Requested memory size per segment", série stm32f4).

Uso:  python figs_resultados.py   -> grava os três PDFs nesta pasta.
Depois copie os PDFs para 01_Artigo/fonte/figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
BL, OR, GN, GR = "#2a5d9f", "#c8611a", "#3f8f4f", "#6b6b6b"   # MLP, 1D CNN, Deep CNN, GRU
RT = "#d9726b"   # parte do runtime (vermelho, como na Figura 1)

# =============================================================================
# difficulty.pdf
# =============================================================================
lv = ["L0", "L1", "L2", "L3", "L4"]
# Acurácia por nível: lida de 04_Resultados/08_niveis/niveis_resumo.csv, gerado por
# 03_Codigo/01_treino_modelos_base/niveis_L0_L4.py (MLP e CNNs em INT8; GRU original em float32,
# porque ela não converte sem desenrolar). Desvio-padrão amostral entre sementes.
import pandas as pd
R = pd.read_csv("../../04_Resultados/08_niveis/niveis_resumo.csv")
def curve(model, col):
    r = R[R.model == model].set_index("level").loc[lv]
    return list(100 * r[col + "_mean"]), list(100 * r[col + "_sd"].fillna(0))
acc = {
    "MLP (INT8)":      (*curve("mlp_64_32", "int8"), BL, "o", "-"),
    "1D CNN (INT8)":   (*curve("cnn_16_32", "int8"), OR, "s", "-"),
    "Deep CNN (INT8)": (*curve("cnn_deep", "int8"), GN, "^", "-"),
    "GRU (float32)":   (*curve("gru_128x1", "float"), GR, "D", "--"),
}
fig, ax = plt.subplots(figsize=(5.15, 2.35))
x = np.arange(5)
for k, (lab, (m, s, c, mk, ls)) in enumerate(acc.items()):
    off = (k - 1.5) * 0.06      # pequeno deslocamento para as barras de erro não se sobreporem
    ax.errorbar(x + off, m, yerr=s, color=c, marker=mk, ms=4, lw=1.4, ls=ls, capsize=2, elinewidth=0.8, label=lab)
ax.axhline(95, color="black", lw=0.7, ls=":")
ax.text(4.25, 96.2, "95% requirement", ha="right", va="bottom", fontsize=7)
ax.axhline(50, color="black", lw=0.7, ls=":")
ax.text(-0.25, 48.5, "chance (50%)", ha="left", va="top", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(lv)
ax.set_xlim(-0.3, 4.3)
ax.set_ylim(40, 103)
ax.set_xlabel("Workload difficulty level")
ax.set_ylabel("Test accuracy (%)")
ax.grid(axis="y", lw=0.4, color="#dddddd")
ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig("difficulty.pdf")

# =============================================================================
# memory.pdf
# =============================================================================
names = ["MLP", "1D CNN", "Deep CNN"]
flash_w, flash_rt = [10.45, 2.93, 12.37], [14.65, 31.43, 32.68]
ram_a, ram_rt = [1.06, 6.52, 8.94], [1.90, 2.94, 3.59]
fig, ax = plt.subplots(1, 2, figsize=(5.15, 2.3))
xx = np.arange(3)
for a, mod, rt, ml, yl, t in [(ax[0], flash_w, flash_rt, "weights", "Flash (KiB)", "(a) Flash"),
                              (ax[1], ram_a, ram_rt, "activations", "RAM (KiB)", "(b) RAM")]:
    a.bar(xx, rt, 0.6, color=RT, edgecolor="black", lw=0.5, label="runtime + graph")
    a.bar(xx, mod, 0.6, bottom=rt, color=BL, edgecolor="black", lw=0.5, label="model (" + ml + ")")
    for i in range(3):
        a.text(i, rt[i] + mod[i], f"{rt[i] + mod[i]:.1f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(xx)
    a.set_xticklabels(names)
    a.set_ylabel(yl)
    a.set_title(t, fontsize=8)
    a.set_ylim(0, max(np.add(rt, mod)) * 1.4)
    a.grid(axis="y", lw=0.4, color="#dddddd")
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.2)
fig.tight_layout()
fig.savefig("memory.pdf")

# =============================================================================
# sweep.pdf
# =============================================================================
def p_mlp(a):            # Dense(a)-Dense(a/2)-Dense(2), entrada 128
    b = a // 2
    return 129 * a + (a + 1) * b + (b + 1) * 2
def p_cnn(a):            # Conv1D(a)-Pool-Conv1D(2a)-GAP-Dense(32)-Dense(2), kernel 3
    b = 2 * a
    return 4 * a + (3 * a + 1) * b + (b + 1) * 32 + 66
mlp_p = [p_mlp(a) for a in (16, 32, 64, 128, 256)]
cnn_p = [p_cnn(a) for a in (4, 8, 16, 32, 64)]
# Totais de Flash e RAM (KiB) de cada modelo, do relatório analyze (série stm32f4)
T = pd.read_csv("../../04_Resultados/01_memoria_estimada_analyze/varredura_totais_stm32f4.csv").set_index("model")
kib = lambda m, c: T.loc[m, c] / 1024
mlp_f = [kib(f"mlp_{a}_{a // 2}", "flash_total_B") for a in (16, 32, 64, 128, 256)]
mlp_r = [kib(f"mlp_{a}_{a // 2}", "ram_total_B") for a in (16, 32, 64, 128, 256)]
cnn_f = [kib(f"cnn_{f}_{2 * f}", "flash_total_B") for f in (4, 8, 16, 32, 64)]
cnn_r = [kib(f"cnn_{f}_{2 * f}", "ram_total_B") for f in (4, 8, 16, 32, 64)]
fig, ax = plt.subplots(1, 2, figsize=(5.15, 2.45))
for a, mv, cv, caps, yl, t in [(ax[0], mlp_f, cnn_f, [(32, "C011", "r"), (64, "G031", "r")], "Flash total (KiB)", "(a) Flash"),
                               (ax[1], mlp_r, cnn_r, [(6, "C011", "r"), (8, "G031", "r")], "RAM total (KiB)", "(b) RAM")]:
    a.plot(mlp_p, mv, "o-", color=BL, ms=4, lw=1.4, label="MLP")
    a.plot(cnn_p, cv, "s-", color=OR, ms=4, lw=1.4, label="1D CNN")
    a.plot(mlp_p[2], mv[2], "o", ms=9, mfc="none", mec="black", mew=0.8)   # modelos base
    a.plot(cnn_p[2], cv[2], "s", ms=9, mfc="none", mec="black", mew=0.8)
    for yv, txt, side in caps:   # rótulo fora do gráfico, à direita, para não cruzar as curvas
        a.axhline(yv, color="black", lw=0.6, ls=":")
        a.text(1.01, yv, txt, transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=6.5)
    a.set_xscale("log")
    a.set_xlim(3e2, 1e5)
    a.set_xlabel("Parameters")
    a.set_ylabel(yl)
    a.set_title(t, fontsize=8)
    a.grid(True, which="major", lw=0.4, color="#dddddd")
ax[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig("sweep.pdf")
print("ok")
