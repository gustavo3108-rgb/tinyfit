"""
TinyFit - Passo 2: modelo de latência por operador e validação leave-one-model-out.

Ideia (Seção 4.4 e Eq. 3 do artigo)
-----------------------------------
Prever a latência só pelo número de MACC (um fator ciclos/MACC único) erra
muito, porque cada tipo de operador tem um custo fixo por chamada e um custo
por MACC diferentes. O modelo por operador ajusta, para cada tipo de operador,
uma reta

    ciclos(camada) = a_op + b_op * MACC(camada)

e soma as camadas do modelo. Para medir a capacidade de PREVER modelos novos,
usamos leave-one-model-out (LOMO): cada modelo é previsto com parâmetros
ajustados nos outros 10.

Preditores comparados (colunas da tabela impressa e da Tabela 8):
  global k : fator ciclos/MACC único, ajustado nos outros modelos
  k(MLP)   : fator calibrado só na MLP base (mlp_64_32), como faria um projetista
  fam aff  : reta sobre o MACC total, por família (MLP ou CNN)
  per-op   : modelo por operador (Eq. 3)

Entrada : summary.csv e layers.csv na pasta atual (gerados por parse.py)
Saídas  : tabela de erros no terminal (% de erro por modelo, MAPE e erro máximo),
          parâmetros a_op/b_op ajustados em todos os modelos (Tabela 7),
          model_results.json (previsões LOMO e parâmetros), usado por fig.py.

Uso:  python model.py

Para outro runtime ou MCU: gere summary.csv/layers.csv com as mesmas colunas
e ajuste a função op() para mapear as camadas nos tipos de operador.
"""
import csv
import json
import numpy as np

S = {r["model"]: r for r in csv.DictReader(open("summary.csv"))}   # modelo -> linha do resumo
L = list(csv.DictReader(open("layers.csv")))                          # todas as camadas
models = list(S)


def op(l):
    """Classifica uma camada num tipo de operador do modelo de latência.

    conv_first : primeira convolução (1 canal de entrada; kernel do X-CUBE-AI
                 menos eficiente, por isso tem parâmetros próprios)
    conv       : demais convoluções
    gap        : último pooling da rede (global average pooling)
    maxpool    : demais poolings
    softmax    : camada não linear final (custo constante)
    dense      : o resto (camadas densas)
    """
    t = l["ltype"]
    n = l["name"]
    if t == "conv2d":
        return "conv_first" if n == "conv2d_1" else "conv"
    if t == "pool":
        last = max(int(x["c_id"]) for x in L if x["model"] == l["model"] and x["ltype"] == "pool")
        return "gap" if int(l["c_id"]) == last else "maxpool"
    if t == "nl":
        return "softmax"
    return "dense"


for l in L:
    l["op"] = op(l)
    l["macc"] = int(l["macc"])
    l["cycles"] = int(l["cycles"])
ops = sorted(set(l["op"] for l in L))


def fit(train):
    """Ajusta (a_op, b_op) por mínimos quadrados para cada tipo de operador.

    train : lista de nomes de modelos usados no ajuste.
    Retorna {op: (a, b)}. Se todas as camadas de um tipo têm o mesmo MACC
    (ou é softmax), usa só a média dos ciclos (b = 0).
    """
    P = {}
    for o in ops:
        xs = np.array([l["macc"] for l in L if l["op"] == o and l["model"] in train], float)
        ys = np.array([l["cycles"] for l in L if l["op"] == o and l["model"] in train], float)
        if len(xs) == 0:
            P[o] = None
            continue
        if o == "softmax" or len(set(xs)) < 2:
            P[o] = (ys.mean(), 0.0)
        else:
            b, a = np.polyfit(xs, ys, 1)   # polyfit devolve (inclinação, intercepto)
            P[o] = (a, b)
    return P


def pred_op(m, P):
    """Ciclos previstos para o modelo m: soma de a_op + b_op*MACC em todas as camadas."""
    return sum(P[l["op"]][0] + P[l["op"]][1] * l["macc"] for l in L if l["model"] == m)


fam = lambda m: "mlp" if m.startswith("mlp") else "cnn"

# --- Leave-one-model-out ---
rows = []   # (modelo, MACC, ciclos medidos, previsão A, A2, B, C)
for m in models:
    tr = [x for x in models if x != m]           # treina sem o modelo m
    true = int(S[m]["cycles"])
    M = int(S[m]["macc"])
    # A: fator global = soma de ciclos / soma de MACC nos modelos de treino
    k = sum(int(S[x]["cycles"]) for x in tr) / sum(int(S[x]["macc"]) for x in tr)
    # A2: fator calibrado só na MLP base
    k2 = int(S["mlp_64_32"]["cycles"]) / int(S["mlp_64_32"]["macc"])
    # B: reta sobre o MACC total, só com modelos da mesma família
    trf = [x for x in tr if fam(x) == fam(m)]
    b, a = np.polyfit([int(S[x]["macc"]) for x in trf], [int(S[x]["cycles"]) for x in trf], 1)
    # C: modelo por operador
    P = fit(tr)
    pA = k * M
    pA2 = k2 * M
    pB = a + b * M
    pC = pred_op(m, P)
    rows.append((m, M, true, pA, pA2, pB, pC))

err = lambda p, t: 100 * (p - t) / t   # erro percentual com sinal
print(f"{'model':12s} {'MACC':>9s} {'meas ms':>8s} | {'global k':>9s} {'k(MLP)':>8s} {'fam aff':>8s} {'per-op':>8s}  (% error)")
E = []
for m, M, t, a, a2, b, c in rows:
    e = [err(a, t), err(a2, t), err(b, t), err(c, t)]
    E.append(e)
    print(f"{m:12s} {M:9d} {t / 1e5:8.3f} | " + " ".join(f"{x:+8.1f}" for x in e))   # 1e5 ciclos = 1 ms a 100 MHz
E = np.abs(np.array(E))
print("MAPE      " + " " * 21 + "| " + " ".join(f"{x:8.1f}" for x in E.mean(0)))
print("max |err| " + " " * 21 + "| " + " ".join(f"{x:8.1f}" for x in E.max(0)))

# Parâmetros finais ajustados com os 11 modelos (Tabela 7): {op: (a ciclos, b ciclos/MACC)}
P = fit(models)
print({o: (round(v[0]), round(v[1], 3)) for o, v in P.items()})
json.dump({"rows": rows, "P": {o: list(v) for o, v in P.items()}}, open("model_results.json", "w"))
