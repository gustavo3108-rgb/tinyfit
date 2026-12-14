"""
TinyFit - Exporta a GRU 16x8 em float, formato Keras 2 / HDF5 (.h5).

Para que serve
--------------
O X-CUBE-AI também aceita modelos Keras .h5 (float), desde que salvos pela
API Keras 2. Este script gera out/gru_16x8_float_keras2.h5 (semente 0, L0),
com lote fixo 1, para testar a importação direta no CubeMX. No artigo, o X-CUBE-AI
8.1 aceitou apenas a versão explícita (manual.py); o .h5 fica como referência.

Também mostra a versão do Keras gravada nos dois .h5 (este e o
gru_128x1_float_keras2.h5 gerado por gru_exp.py), para conferir que são Keras 2.
Rode gru_exp.py antes, senão o segundo .h5 não existe.

Uso:  python gru_export_h5.py
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")

import h5py
import numpy as np
import tf_keras as keras
from tf_keras import layers

import gru_exp as g   # dados e arquitetura (mesma pasta)


def main():
    seed = 0
    keras.utils.set_random_seed(seed)
    X, y = g.generate(np.random.default_rng(seed), "L0")
    Xtr, Xva, Xte, ytr, yva, yte = g.split(X, y, seed)
    steps, feat = 16, 8
    r = lambda a: a.reshape(len(a), steps, feat)

    keras.utils.set_random_seed(seed)
    m = g.build(steps, feat, False)
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    m.fit(r(Xtr), ytr, epochs=20, batch_size=32, verbose=0)

    # cópia com lote fixo 1 (formas estáticas), que é a que vai para o .h5
    mb = keras.Sequential([
        layers.Input(shape=(steps, feat), batch_size=1),
        layers.GRU(16),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid")], name="gru_16x8")
    mb.set_weights(m.get_weights())
    path16 = os.path.join(g.OUT, "gru_16x8_float_keras2.h5")
    mb.save(path16)
    print("acc float (teste):", float(((m.predict(r(Xte), verbose=0)[:, 0] > 0.5) == yte).mean()))

    # confere a versão do Keras registrada em cada arquivo
    with h5py.File(path16) as f:
        print(path16, f.attrs.get("keras_version"), f.attrs.get("backend"))
    path128 = os.path.join(g.OUT, "gru_128x1_float_keras2.h5")
    if os.path.exists(path128):
        with h5py.File(path128) as f:
            print(path128, f.attrs.get("keras_version"))


if __name__ == "__main__":
    main()
