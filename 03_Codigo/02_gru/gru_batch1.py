"""
TinyFit - GRU desenrolada pelo próprio Keras com lote fixo 1 (Tabela 11, linhas "conv.-unrolled").

O que faz
---------
Treina a GRU do Keras (semente 0, nível L0) nos formatos 16x8 e 8x16 e copia
os pesos para uma cópia com `unroll=True` e `batch_size=1` fixo na entrada.
Com o lote fixo, o conversor do TFLite gera um grafo bem menor (sem os
operadores de forma dinâmica: SHAPE, FILL, PACK, TRANSPOSE).

Resultado:
  - 16x8: 241 operadores, roda no TFLM (9,15 ms) mas o X-CUBE-AI 8.1 recusa
          (por isso existe manual.py);
  - 8x16: 121 operadores, 4,64 ms no TFLM, acurácia L1 menor (94,8%).

Saídas: out/gru_b1_16x8_int8.tflite e out/gru_b1_8x16_int8.tflite
(os mesmos arquivos de 02_Modelos/gru/).

Uso:  python gru_batch1.py
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
import numpy as np
import tf_keras as keras
from tf_keras import layers

import gru_exp as g   # dados, treino, conversão INT8 e avaliação (mesma pasta)


def main():
    seed = 0
    keras.utils.set_random_seed(seed)
    X, y = g.generate(np.random.default_rng(seed), "L0")
    Xtr, Xva, Xte, ytr, yva, yte = g.split(X, y, seed)
    for steps, feat in [(16, 8), (8, 16)]:
        r = lambda a: a.reshape(len(a), steps, feat)

        # treina a versão com laço (igual a gru_exp.py)
        keras.utils.set_random_seed(seed)
        m = g.build(steps, feat, False)
        m.compile("adam", "binary_crossentropy")
        m.fit(r(Xtr), ytr, epochs=20, batch_size=32, verbose=0)

        # mesma arquitetura, desenrolada e com lote fixo 1; recebe os pesos treinados
        mb = keras.Sequential([
            layers.Input(shape=(steps, feat), batch_size=1),
            layers.GRU(16, unroll=True),
            layers.Dense(8, activation="relu"),
            layers.Dense(1, activation="sigmoid")])
        mb.set_weights(m.get_weights())

        b = g.to_int8(mb, r(Xtr)[:100])
        ops = g.ops_of(b)
        print(steps, feat, "bytes", len(b), "ops", len(ops), Counter(ops),
              "acc", g.acc_tflite(b, r(Xte), yte))
        open(os.path.join(g.OUT, f"gru_b1_{steps}x{feat}_int8.tflite"), "wb").write(b)


if __name__ == "__main__":
    main()
