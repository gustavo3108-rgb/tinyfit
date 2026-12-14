"""
TinyFit - Passo 3: Figura 6 do artigo (latency_f411.pdf / .png).

(a) latência medida x MACC por inferência, em escala log, para as MLPs,
    as CNNs 1D e a CNN Deep. Mostra que modelos com MACC parecido podem ter
    latências bem diferentes (anotação da cnn_4_8 x mlp_64_32).
(b) latência prevista x medida no leave-one-model-out, comparando o fator
    ciclos/MACC único com o modelo por operador. A diagonal é a previsão perfeita.

Entrada : summary.csv (parse.py) e model_results.json (model.py) na pasta atual.
Saída   : latency_f411.pdf e latency_f411.png (200 dpi) na pasta atual.

Uso:  python fig.py

Os valores da anotação e os MAPE da legenda estão fixos no texto. Se os dados
mudarem, atualize-os com a saída de model.py.
"""
import csv
import json
import matplotlib
matplotlib.use("Agg")            # gera arquivos sem abrir janela
import matplotlib.pyplot as plt

S = list(csv.DictReader(open("summary.csv")))
R = json.load(open("model_results.json"))["rows"]   # (modelo, MACC, medido, A, A2, B, C) em ciclos

# Estilo comum às figuras do artigo
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
BL = "#2a5d9f"   # azul (MLP / per-operator)
OR = "#c8611a"   # laranja (CNN)
GR = "#6b6b6b"   # cinza (Deep CNN / fator único)

fig, ax = plt.subplots(1, 2, figsize=(5.15, 2.45))   # 5.15 in = text width of the journal template

# ---- (a) latência x MACC ----
for fam, c, mk, lab in [("mlp", BL, "o", "MLP"), ("cnn", OR, "s", "1D CNN")]:
    pts = [(int(s["macc"]), float(s["ms"])) for s in S if s["model"].startswith(fam) and s["model"] != "cnn_deep"]
    ax[0].plot(*zip(*pts), marker=mk, color=c, lw=1.5, ms=5, label=lab)
d = [s for s in S if s["model"] == "cnn_deep"][0]
ax[0].plot(int(d["macc"]), float(d["ms"]), marker="D", color=GR, ms=5, ls="none", label="Deep CNN")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("MACC per inference")
ax[0].set_ylabel("Measured latency (ms)")
ax[0].set_title("(a) STM32F411 @ 100 MHz", fontsize=8)
ax[0].grid(True, which="major", lw=0.4, color="#dddddd")
ax[0].legend(frameon=False, fontsize=7, loc="lower right")
ax[0].annotate("cnn_4_8: 1.41 ms\nmlp_64_32: 0.41 ms\n(with 1.2\u00d7 the MACC)", xy=(8756, 1.414),
               xytext=(1.9e3, 6.0), fontsize=7, arrowprops=dict(arrowstyle="-", color=GR, lw=0.6),
               bbox=dict(facecolor="white", edgecolor="none", pad=0.5))   # fundo branco: o texto não se mistura à grade

# ---- (b) previsto x medido (LOMO); ciclos / 1e5 = ms a 100 MHz ----
meas = [r[2] / 1e5 for r in R]
ax[1].plot(meas, [r[3] / 1e5 for r in R], "^", color=GR, ms=5, mfc="white", label="single factor: 38%")
ax[1].plot(meas, [r[6] / 1e5 for r in R], "o", color=BL, ms=5, label="per operator: 6%")
lo, hi = 0.08, 80
ax[1].plot([lo, hi], [lo, hi], color="#999999", lw=0.8, ls="--")   # diagonal y = x
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlim(lo, hi)
ax[1].set_ylim(lo, hi)
ax[1].set_xlabel("Measured latency (ms)")
ax[1].set_ylabel("Predicted latency (ms)")
ax[1].set_title("(b) Leave-one-model-out prediction", fontsize=8)
ax[1].grid(True, which="major", lw=0.4, color="#dddddd")
ax[1].legend(frameon=False, fontsize=7, loc="upper left", title="mean error", title_fontsize=7)

fig.tight_layout()
fig.savefig("latency_f411.pdf")
fig.savefig("latency_f411.png", dpi=200)
