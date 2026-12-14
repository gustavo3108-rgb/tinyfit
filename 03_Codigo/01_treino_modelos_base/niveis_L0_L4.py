"""
TinyFit - acurácia dos modelos por nível de dificuldade (L0-L4) e da varredura de tamanho.

O que faz
---------
1. Gera o conjunto sintético de vibração em cinco níveis de dificuldade (L0-L4).
   L0 e L1 são idênticos aos de 02_gru/gru_exp.py; L2-L4 seguem a Tabela de níveis
   do artigo (amplitude A menor e mais ruído).
2. Treina e avalia, em cada nível e semente:
     - os modelos base: mlp_64_32, cnn_16_32 e cnn_deep (float32 e INT8);
     - a GRU original 128x1 (só float32: ela não converte sem desenrolar).
   Sementes: 0-4 em L0 e 0-2 em L1-L4, como no artigo.
3. Treina a varredura de tamanho (5 MLPs e 5 CNNs 1D) em L0, sementes 0-4, e mede a
   acurácia INT8 (o artigo afirma que todas ficam em pelo menos 99,25%).

Saídas (na pasta indicada por --out, padrão "resultados_niveis/")
------------------------------------------------------------------
  niveis_por_semente.csv    uma linha por (nível, semente, modelo)
  niveis_resumo.csv         média e desvio-padrão por (nível, modelo)
  varredura_L0.csv          uma linha por (modelo da varredura, semente)

Uso
---
  python niveis_L0_L4.py [--out resultados_niveis] [--quick]
  --quick roda só a semente 0 (teste rápido do script).

Configuração igual à do notebook 01_treino_modelos_base: 2.000 janelas de 128 amostras,
divisão 70/10/20 estratificada, Adam (lr 0,001), 20 épocas, lote 32, quantização INT8
completa calibrada com 100 janelas do treino.
"""
import argparse
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers
from sklearn.model_selection import train_test_split

N, W, EPOCHS, BATCH, NCAL = 2000, 128, 20, 32, 100

# Níveis de dificuldade: (A, sigma_normal, sigma_anomalia)
LEVELS = {"L0": (0.30, 0.10, 0.15), "L1": (0.20, 0.20, 0.20), "L2": (0.12, 0.25, 0.25),
          "L3": (0.08, 0.30, 0.30), "L4": (0.05, 0.35, 0.35)}


def generate(rng, level):
    """Mesmo gerador de 02_gru/gru_exp.py (ver a docstring de lá)."""
    A, s0, s1 = LEVELS[level]
    t = np.linspace(0, 1, W)
    X = np.empty((N, W), np.float32)
    y = np.empty(N, np.int64)
    for i in range(N):
        sig = np.sin(2 * np.pi * 5 * t)
        if rng.random() > 0.5:
            sig = (sig + s0 * rng.standard_normal(W)) * rng.uniform(0.9, 1.1)
            lab = 0
        else:
            sig = sig + A * np.sin(2 * np.pi * rng.uniform(15, 25) * t)
            sig = (sig + s1 * rng.standard_normal(W)) * rng.uniform(0.8, 1.2)
            lab = 1
        X[i], y[i] = sig, lab
    return X, y


def split(X, y, seed):
    """Treino / validação / teste = 70 / 10 / 20, estratificado."""
    Xa, Xte, ya, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xa, ya, test_size=0.125, stratify=ya, random_state=seed)
    return Xtr, Xva, Xte, ytr, yva, yte


# ---------------- modelos ----------------
def mlp(a, b):
    return keras.Sequential([layers.Input(shape=(W,)), layers.Dense(a, activation="relu"),
                             layers.Dense(b, activation="relu"), layers.Dense(2, activation="softmax")])


def cnn(f1, f2):
    return keras.Sequential([layers.Input(shape=(W, 1)), layers.Conv1D(f1, 3, activation="relu"),
                             layers.MaxPooling1D(2), layers.Conv1D(f2, 3, activation="relu"),
                             layers.GlobalAveragePooling1D(), layers.Dense(32, activation="relu"),
                             layers.Dense(2, activation="softmax")])


def cnn_deep():
    return keras.Sequential([layers.Input(shape=(W, 1)),
                             layers.Conv1D(16, 3, activation="relu"), layers.MaxPooling1D(2),
                             layers.Conv1D(32, 3, activation="relu"), layers.MaxPooling1D(2),
                             layers.Conv1D(64, 3, activation="relu"), layers.GlobalAveragePooling1D(),
                             layers.Dense(64, activation="relu"), layers.Dense(2, activation="softmax")])


def gru_original():
    return keras.Sequential([layers.Input(shape=(W, 1)), layers.GRU(16),
                             layers.Dense(8, activation="relu"), layers.Dense(1, activation="sigmoid")])


# nome: (construtor, entrada sequencial?, saída binária?, converter para INT8?)
BASE = {"mlp_64_32": (lambda: mlp(64, 32), False, False, True),
        "cnn_16_32": (lambda: cnn(16, 32), True, False, True),
        "cnn_deep": (cnn_deep, True, False, True),
        "gru_128x1": (gru_original, True, True, False)}
SWEEP = {**{f"mlp_{a}_{a // 2}": (lambda a=a: mlp(a, a // 2), False, False, True) for a in (16, 32, 64, 128, 256)},
         **{f"cnn_{f}_{2 * f}": (lambda f=f: cnn(f, 2 * f), True, False, True) for f in (4, 8, 16, 32, 64)}}


# ---------------- treino e avaliação ----------------
def to_int8(model, Xcal):
    def rep():
        for i in range(len(Xcal)):
            yield [Xcal[i:i + 1].astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    return c.convert()


def acc_int8(tfl, X, y):
    itp = tf.lite.Interpreter(model_content=tfl)
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]
    (si, zi), (so, zo) = inp["quantization"], out["quantization"]
    ok = 0
    for i in range(len(X)):
        itp.set_tensor(inp["index"], np.clip(np.round(X[i:i + 1] / si + zi), -128, 127).astype(np.int8))
        itp.invoke()
        p = (itp.get_tensor(out["index"]).astype(np.float32) - zo) * so
        ok += int(p[0].argmax() == y[i])
    return ok / len(X)


def run(name, spec, data, seed):
    build, seq, binary, int8 = spec
    Xtr, Xva, Xte, ytr, yva, yte = data
    if seq:
        Xtr, Xva, Xte = Xtr[..., None], Xva[..., None], Xte[..., None]
    keras.utils.set_random_seed(seed)
    m = build()
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy" if binary else "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    m.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, validation_data=(Xva, yva), verbose=0)
    p = m.predict(Xte, verbose=0)
    pred = (p[:, 0] > 0.5).astype(int) if binary else p.argmax(axis=1)
    row = dict(model=name, params=m.count_params(), acc_float=float((pred == yte).mean()),
               train_s=round(time.time() - t0, 1))
    row["acc_int8"] = acc_int8(to_int8(m, Xtr[:NCAL]), Xte, yte) if int8 else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="resultados_niveis")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds_l0 = [0] if a.quick else [0, 1, 2, 3, 4]
    seeds_lx = [0] if a.quick else [0, 1, 2]

    rows = []
    for level in LEVELS:
        for seed in (seeds_l0 if level == "L0" else seeds_lx):
            data = split(*generate(np.random.default_rng(seed), level), seed)
            for name, spec in BASE.items():
                r = dict(level=level, seed=seed, **run(name, spec, data, seed))
                rows.append(r)
                print(f"{level} seed {seed} {name:10s} float {r['acc_float']:.4f} int8 {r['acc_int8']:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "niveis_por_semente.csv"), index=False)
    df = pd.DataFrame(rows)
    res = df.groupby(["level", "model"], sort=False).agg(
        n=("seed", "count"), float_mean=("acc_float", "mean"), float_sd=("acc_float", "std"),
        int8_mean=("acc_int8", "mean"), int8_sd=("acc_int8", "std")).reset_index()
    res.to_csv(os.path.join(a.out, "niveis_resumo.csv"), index=False)
    print(res.round(4).to_string())

    sw = []
    for seed in seeds_l0:
        data = split(*generate(np.random.default_rng(seed), "L0"), seed)
        for name, spec in SWEEP.items():
            r = dict(seed=seed, **run(name, spec, data, seed))
            sw.append(r)
            print(f"sweep seed {seed} {name:12s} int8 {r['acc_int8']:.4f}", flush=True)
        pd.DataFrame(sw).to_csv(os.path.join(a.out, "varredura_L0.csv"), index=False)
    s = pd.DataFrame(sw)
    print("menor acurácia INT8 da varredura em L0:", s["acc_int8"].min())


if __name__ == "__main__":
    main()
