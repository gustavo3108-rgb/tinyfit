"""
TinyFit - Experimento da GRU (Seção 6.9 e Tabela 11 do artigo).

O que este script faz
---------------------
A GRU original do TCC lê a janela de 128 amostras como 128 passos de 1 valor
(formato 128x1). Com esse formato, o conversor do TFLite gera um laço com
`TensorList`, que o X-CUBE-AI 8.1 não aceita, e a versão "desenrolada" passa
de 1 MB. Aqui testamos a REFORMULAÇÃO da entrada: a mesma janela de 128 amostras
é lida como menos passos com mais valores por passo (32x4, 16x8, 8x16).

Para cada nível de dificuldade (L0, L1), semente e formato, o script:
  1. gera o conjunto de dados sintético (seno de 5 Hz; anomalia = componente
     de 15-25 Hz + mais ruído);
  2. treina uma GRU com 16 unidades + Dense(8) + Dense(1, sigmoide);
  3. copia os pesos para uma versão com `unroll=True` (sem laço);
  4. converte para TFLite INT8 completo (entrada e saída int8) e mede a
     acurácia do modelo INT8 no conjunto de teste;
  5. registra tamanho do .tflite, número de operadores e tipos de operador.

Saídas (pasta `out/`, ao lado deste script)
-------------------------------------------
  gru_results.json                 uma linha por (nível, semente, formato)
  gru_128x1_float_keras2.h5        GRU original float (Keras 2 / HDF5), semente 0, L0
  gru_<P>x<F>_unroll_int8.tflite   versões desenroladas INT8, semente 0, L0

Funções reutilizáveis
---------------------
Os outros scripts da pasta (manual.py, gru_batch1.py, gru_export_h5.py)
importam daqui: generate, split, build, to_int8, acc_tflite, ops_of.
O experimento completo só roda quando o arquivo é executado diretamente:

    python gru_exp.py        # ~10-15 min em CPU

Requisitos: tensorflow 2.21 + tf_keras 2.21 (API Keras 2), numpy, scikit-learn.
"""
import os
import sys
import json
import time

# Usa a API Keras 2 (pacote tf_keras). O Keras 3 salva .h5 num formato que o
# X-CUBE-AI 8.1 não lê, e muda detalhes da GRU. Precisa vir antes do import do TF.
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # silencia os logs informativos do TF

import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers
from sklearn.model_selection import train_test_split

# Pasta de saída: sempre ao lado deste arquivo, independente de onde se roda.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Parâmetros do experimento (iguais aos dos modelos base do artigo)
# ---------------------------------------------------------------------------
N = 2000        # janelas por conjunto de dados (metade normal, metade anômala, em média)
W = 128         # amostras por janela
EPOCHS = 20     # épocas de treino (mesmo valor para todos os modelos)
BATCH = 32      # tamanho do lote no treino
NCAL = 100      # janelas do TREINO usadas para calibrar a quantização INT8

# Níveis de dificuldade (Tabela 3 do artigo): (A, sigma_normal, sigma_anomalia)
#   A       = amplitude da componente de 15-25 Hz que caracteriza a anomalia
#   sigma_* = desvio-padrão do ruído gaussiano em cada classe
# Os níveis L2-L4 do artigo seguem o mesmo padrão (A menor, mais ruído);
# este experimento usa só L0 e L1.
LEVELS = {"L0": (0.30, 0.10, 0.15), "L1": (0.20, 0.20, 0.20)}


def generate(rng, level="L0"):
    """Gera o conjunto de dados sintético de vibração.

    Parâmetros
    ----------
    rng   : numpy.random.Generator (ex.: np.random.default_rng(semente)).
            Toda a aleatoriedade passa por ele, então a mesma semente gera
            sempre os mesmos dados.
    level : chave de LEVELS ("L0" ou "L1").

    Retorna
    -------
    X : float32, forma (N, W)  - janelas de sinal
    y : int64,   forma (N,)    - 0 = normal, 1 = anomalia

    Classe normal : seno de 5 Hz + ruído sigma_normal, ganho aleatório 0,9-1,1.
    Classe anômala: seno de 5 Hz + seno de frequência sorteada em 15-25 Hz com
                    amplitude A + ruído sigma_anomalia, ganho 0,8-1,2.
    """
    A, s0, s1 = LEVELS[level]
    t = np.linspace(0, 1, W)          # 1 s de sinal amostrado em W pontos
    X = np.empty((N, W), np.float32)
    y = np.empty(N, np.int64)
    for i in range(N):
        sig = np.sin(2 * np.pi * 5 * t)
        if rng.random() > 0.5:        # sorteia a classe de cada janela
            sig = (sig + s0 * rng.standard_normal(W)) * rng.uniform(0.9, 1.1)
            lab = 0
        else:
            sig = sig + A * np.sin(2 * np.pi * rng.uniform(15, 25) * t)
            sig = (sig + s1 * rng.standard_normal(W)) * rng.uniform(0.8, 1.2)
            lab = 1
        X[i] = sig
        y[i] = lab
    return X, y


def split(X, y, seed):
    """Divide em treino / validação / teste = 70% / 10% / 20%, estratificado.

    Primeiro separa 20% para teste; dos 80% restantes, 12,5% (= 10% do total)
    viram validação. O teste nunca é visto no treino nem na calibração.
    Retorna Xtr, Xva, Xte, ytr, yva, yte.
    """
    Xa, Xte, ya, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xa, ya, test_size=0.125, stratify=ya, random_state=seed)
    return Xtr, Xva, Xte, ytr, yva, yte


def build(steps, feat, unroll, units=16, reset_after=True):
    """Cria a GRU do artigo: GRU(units) -> Dense(8, ReLU) -> Dense(1, sigmoide).

    steps, feat : formato da entrada (passos x valores por passo); steps*feat = W.
    unroll      : True expande o laço recorrente em `steps` cópias dos operadores
                  (necessário para converter sem TensorList).
    reset_after : semântica padrão do Keras 2 (dois vetores de bias). manual.py
                  reproduz exatamente essa semântica.

    Para trocar a GRU por outra arquitetura, basta manter a mesma assinatura.
    """
    return keras.Sequential(
        [layers.Input(shape=(steps, feat)),
         layers.GRU(units, unroll=unroll, reset_after=reset_after),
         layers.Dense(8, activation="relu"),
         layers.Dense(1, activation="sigmoid")],
        name=f"gru_{steps}x{feat}" + ("_u" if unroll else ""))


def to_int8(model, Xcal):
    """Converte um modelo Keras para TFLite com quantização INT8 completa.

    Pesos, ativações, entrada e saída ficam em int8 (é o que os runtimes de
    MCU esperam). `Xcal` são janelas do TREINO usadas para estimar as faixas
    das ativações (dataset representativo). Retorna o .tflite em bytes.
    Lança exceção se o conversor não conseguir gerar o modelo.
    """
    def rep():
        for i in range(len(Xcal)):
            yield [Xcal[i:i + 1].astype(np.float32)]   # uma janela por vez (batch 1)

    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]  # só operadores INT8
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    return c.convert()


def acc_tflite(b, X, y):
    """Acurácia de um .tflite INT8 (saída sigmoide de 1 valor) no conjunto (X, y).

    Quantiza cada janela com a escala/zero-point da entrada, roda o
    interpretador do TFLite, desquantiza a saída e usa limiar 0,5.
    É a acurácia "INT8" relatada no artigo (não a do Keras float).
    """
    it = tf.lite.Interpreter(model_content=b)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i["quantization"]      # escala e zero-point da entrada
    so, zo = o["quantization"]      # escala e zero-point da saída
    p = []
    for k in range(len(X)):
        xq = np.clip(np.round(X[k:k + 1] / si + zi), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], xq)
        it.invoke()
        prob = ((it.get_tensor(o["index"]).astype(np.float32) - zo) * so)[0, 0]
        p.append(int(prob > 0.5))
    return float((np.array(p) == y).mean())


def ops_of(b):
    """Lista o nome de cada operador do grafo do .tflite, na ordem de execução.

    len(ops_of(b)) é o "número de operadores" usado no artigo, que explica o
    custo da GRU (Seção 6.9). Usa uma API interna do interpretador do TFLite.
    """
    it = tf.lite.Interpreter(model_content=b)
    return [d["op_name"] for d in it._get_ops_details()]


# ---------------------------------------------------------------------------
# Experimento completo (só roda com `python gru_exp.py`)
# ---------------------------------------------------------------------------
# Formatos testados: (passos, valores por passo). 128x1 é a GRU original.
CONFIGS = [(128, 1), (32, 4), (16, 8), (8, 16)]
SEEDS = [0, 1, 2, 3, 4]   # L0 usa as 5 sementes; L1 usa as 3 primeiras


def main():
    rows = []
    for level in ["L0", "L1"]:
        for seed in (SEEDS if level == "L0" else SEEDS[:3]):
            keras.utils.set_random_seed(seed)
            X, y = generate(np.random.default_rng(seed), level)
            Xtr, Xva, Xte, ytr, yva, yte = split(X, y, seed)
            for steps, feat in CONFIGS:
                r = lambda a: a.reshape(len(a), steps, feat)   # (n, 128) -> (n, passos, valores)

                # 1) treina a versão com laço (unroll=False): mais rápida de treinar
                keras.utils.set_random_seed(seed)
                m = build(steps, feat, unroll=False)
                m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
                t0 = time.time()
                m.fit(r(Xtr), ytr, epochs=EPOCHS, batch_size=BATCH,
                      validation_data=(r(Xva), yva), verbose=0)
                accf = float(((m.predict(r(Xte), verbose=0)[:, 0] > 0.5) == yte).mean())
                row = dict(level=level, seed=seed, cfg=f"{steps}x{feat}",
                           params=m.count_params(), acc_float=accf,
                           train_s=round(time.time() - t0, 1))

                # 2) só para a GRU original: salva o .h5 e confirma que a
                #    conversão padrão (com laço) falha por causa do TensorList
                if steps == 128 and seed == 0 and level == "L0":
                    m.save(f"{OUT}/gru_128x1_float_keras2.h5")
                    try:
                        to_int8(m, r(Xtr)[:NCAL])
                        row["std_conv"] = "ok"
                    except Exception as e:
                        row["std_conv"] = "fail: " + str(e).splitlines()[0][:120]

                # 3) copia os pesos para a versão desenrolada e converte para INT8
                mu = build(steps, feat, unroll=True)
                mu.set_weights(m.get_weights())
                try:
                    b = to_int8(mu, r(Xtr)[:NCAL])
                    row.update(int8="ok", tflite_bytes=len(b), acc_int8=acc_tflite(b, r(Xte), yte))
                    ops = ops_of(b)
                    row["n_ops"] = len(ops)
                    row["op_types"] = sorted(set(ops))
                    if seed == 0 and level == "L0":
                        open(f"{OUT}/gru_{steps}x{feat}_unroll_int8.tflite", "wb").write(b)
                except Exception as e:
                    row.update(int8="fail: " + str(e).splitlines()[0][:120])
                rows.append(row)
                print(json.dumps(row), flush=True)
    json.dump(rows, open(f"{OUT}/gru_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
