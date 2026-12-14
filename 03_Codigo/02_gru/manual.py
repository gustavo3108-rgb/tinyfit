"""
TinyFit - GRU "explícita", montada camada a camada (aceita pelo X-CUBE-AI 8.1).

Por que existe
--------------
Mesmo desenrolada, a GRU do Keras convertida para TFLite usa operadores e
formas que o X-CUBE-AI 8.1 recusa. Aqui a mesma GRU é escrita "à mão" só com
Dense, fatiamento, soma, multiplicação, sigmoide e tanh. Os pesos de cada
passo de tempo são COMPARTILHADOS (as mesmas duas camadas Dense em todos os
passos), então o modelo tem os mesmos parâmetros da GRU treinada.

Este é o modelo `gru_manual_16x8_int8.tflite` da Tabela 11 do artigo
(5,51 ms no X-CUBE-AI e 10,6 ms no TFLM com CMSIS-NN, na STM32F411).

Equações implementadas (Keras GRU, reset_after=True, ordem das portas z, r, h):
    xz, xr, xh = W_x · x_t + b_x           (camada "gru_x")
    hz, hr, hh = W_h · h_{t-1} + b_h       (camada "gru_h")
    z  = sigmoid(xz + hz)                  porta de atualização
    r  = sigmoid(xr + hr)                  porta de reset
    n  = tanh(xh + r * hh)                 candidato
    h_t = z * h_{t-1} + (1 - z) * n

O que o script faz
------------------
Para os formatos 16x8, 8x16 e 32x4 (semente 0, nível L0):
  1. treina a GRU do Keras (mesma de gru_exp.py);
  2. monta a versão explícita e copia os pesos;
  3. confere que as duas dão a mesma saída float (maxdiff ~1e-7);
  4. converte para INT8, conta operadores e mede a acurácia INT8;
  5. grava out/gru_manual_<P>x<F>_int8.tflite.

Uso:  python manual.py
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers

import gru_exp as g   # dados, treino, conversão INT8 e avaliação (mesma pasta)

OUT = g.OUT


def manual_gru(steps, feat, units=16, batch=1):
    """Monta a GRU explícita com pesos compartilhados entre os passos.

    steps, feat : formato da entrada (passos x valores por passo).
    units       : unidades da GRU (16 no artigo).
    batch       : lote fixo (1). Formas estáticas facilitam a vida dos runtimes de MCU.

    As duas Dense recorrentes chamam-se "gru_x" e "gru_h"; copy_from_keras_gru
    usa esses nomes para preencher os pesos.
    """
    inp = layers.Input(shape=(steps, feat), batch_size=batch)
    dx = layers.Dense(3 * units, name="gru_x")   # kernel de entrada + bias de entrada
    dh = layers.Dense(3 * units, name="gru_h")   # kernel recorrente + bias recorrente
    h = None
    for t in range(steps):
        # x_t: fatia do passo t  -> (batch, feat)
        xt = layers.Lambda(lambda v, t=t: v[:, t, :], name=f"x{t}")(inp)
        xp = dx(xt)
        # separa as três portas (ordem do Keras: z, r, h)
        xz, xr, xh = [layers.Lambda(lambda v, k=k: v[:, k * units:(k + 1) * units])(xp)
                      for k in range(3)]
        if h is None:
            # Primeiro passo: h0 = 0, então W_h·h0 + b_h = b_h. Para obter b_h com uma
            # forma estática, aplicamos gru_h a um vetor de zeros derivado de xp.
            # (A primeira linha abaixo não é usada; ficou do original e não altera o grafo final.)
            hp = layers.Lambda(lambda v: tf.zeros_like(v))(xp)
            hp = dh(layers.Lambda(lambda v: v[:, :units] * 0.0)(xp))
        else:
            hp = dh(h)
        hz, hr, hh = [layers.Lambda(lambda v, k=k: v[:, k * units:(k + 1) * units])(hp)
                      for k in range(3)]
        z = layers.Activation("sigmoid")(layers.Add()([xz, hz]))
        r = layers.Activation("sigmoid")(layers.Add()([xr, hr]))
        n = layers.Activation("tanh")(layers.Add()([xh, layers.Multiply()([r, hh])]))
        if h is None:
            # h1 = (1 - z) * n   (o termo z * h0 é zero)
            h = layers.Multiply()([layers.Lambda(lambda v: 1.0 - v)(z), n])
        else:
            h = layers.Add()([layers.Multiply()([z, h]),
                              layers.Multiply()([layers.Lambda(lambda v: 1.0 - v)(z), n])])
    d = layers.Dense(8, activation="relu")(h)
    out = layers.Dense(1, activation="sigmoid")(d)
    return keras.Model(inp, out, name=f"gru_manual_{steps}x{feat}")


def copy_from_keras_gru(mk, mm, units=16):
    """Copia os pesos de uma GRU Keras treinada (mk, de gru_exp.build) para a explícita (mm).

    A GRU do Keras guarda [kernel (feat, 3u), recurrent_kernel (u, 3u), bias (2, 3u)];
    com reset_after=True, bias[0] é o bias de entrada e bias[1] o recorrente.
    As duas Dense finais são copiadas na ordem em que aparecem.
    """
    k, rk, b = mk.layers[0].get_weights()
    mm.get_layer("gru_x").set_weights([k, b[0]])
    mm.get_layer("gru_h").set_weights([rk, b[1]])
    dl = [l for l in mm.layers if isinstance(l, layers.Dense) and l.name not in ("gru_x", "gru_h")]
    dl[0].set_weights(mk.layers[1].get_weights())
    dl[1].set_weights(mk.layers[2].get_weights())


def main():
    seed = 0
    keras.utils.set_random_seed(seed)
    X, y = g.generate(np.random.default_rng(seed), "L0")
    Xtr, Xva, Xte, ytr, yva, yte = g.split(X, y, seed)
    for steps, feat in [(16, 8), (8, 16), (32, 4)]:
        r = lambda a: a.reshape(len(a), steps, feat)

        # 1) GRU do Keras, treinada como em gru_exp.py
        keras.utils.set_random_seed(seed)
        mk = g.build(steps, feat, False)
        mk.compile("adam", "binary_crossentropy")
        mk.fit(r(Xtr), ytr, epochs=20, batch_size=32, verbose=0)

        # 2) versão explícita com os mesmos pesos
        mm = manual_gru(steps, feat)
        copy_from_keras_gru(mk, mm)

        # 3) equivalência em float (50 janelas de teste, uma por vez porque batch=1)
        pk = mk.predict(r(Xte[:50]), verbose=0)[:, 0]
        pm = np.array([mm.predict(r(Xte[i:i + 1]), verbose=0)[0, 0] for i in range(50)])

        # 4) conversão INT8, contagem de operadores e acurácia
        b = g.to_int8(mm, r(Xtr)[:100])
        ops = g.ops_of(b)
        acc_float = float(((mk.predict(r(Xte), verbose=0)[:, 0] > 0.5) == yte).mean())
        print(steps, feat,
              "maxdiff float", float(np.abs(pk - pm).max()),
              "bytes", len(b), "ops", len(ops), dict(Counter(ops)),
              "acc_int8", g.acc_tflite(b, r(Xte), yte),
              "acc_float", acc_float)

        # 5) grava o .tflite (o 16x8 é o usado no artigo)
        open(os.path.join(OUT, f"gru_manual_{steps}x{feat}_int8.tflite"), "wb").write(b)


if __name__ == "__main__":
    main()
