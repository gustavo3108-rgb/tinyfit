"""
TinyFit - Memória dos firmwares TensorFlow Lite Micro, a partir do .map (Tabela 10).

Para que serve
--------------
Soma a Flash e a RAM de um firmware TFLM (03_Codigo/06_firmware_tflm) por
componente, para comparar com o X-CUBE-AI:

  tflm       biblioteca libtensorflow-microlite.a (interpretador + kernels)
  model      os .tflite embutidos (models/*.cc, viram arrays em Flash)
  arena      a "tensor arena" (g_arena em main.cc), memória de trabalho do TFLM
  app        main.cc, board.c, startup.c (sem a arena)
  toolchain  newlib-nano, libm, libgcc, libstdc++

Seções .data contam nas duas memórias (o valor inicial fica em Flash e é
copiado para a RAM no boot).

Uso
---
Compile um firmware com um modelo só (o Makefile sempre gera o .map):

    make -f Makefile.txt KERN=cmsis_nn MODELS=cnn_16_32 EXTRA=-DONLY_MODEL=cnn_16_32 NAME=mem_cnn_16_32

e passe os .map gerados:

    python tflmmap.py ../06_firmware_tflm/build/mem_*/mem_*.map

Para outro MCU, ajuste as faixas de endereço de Flash e RAM em parse().
"""
import re
import sys
import collections


def parse(fn):
    """Devolve {grupo: Counter({'flash'|'ram'|'data': bytes})} para o .map dado.

    Trata as linhas de seção em um ou dois níveis, como em mapparse.py.
    """
    t = open(fn, errors="replace").read()
    mm = t[t.index("Linker script and memory map"):]
    lines = mm.split("\n")
    out = collections.defaultdict(collections.Counter)
    for k, l in enumerate(lines):
        m = re.match(r"^ (\.[^\s]+|COMMON)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+)$", l)
        if m:
            name, a, s, obj = m.groups()
        else:
            m2 = re.match(r"^ (\.[^\s]+|COMMON)$", l)
            if not (m2 and k + 1 < len(lines)):
                continue
            m3 = re.match(r"^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+)$", lines[k + 1])
            if not m3:
                continue
            name = m2.group(1)
            a, s, obj = m3.groups()
        a = int(a, 16)
        s = int(s, 16)
        if s == 0 or a == 0:
            continue
        # região pelo endereço (STM32F411: 512 KB de Flash, 128 KB de RAM)
        if 0x08000000 <= a < 0x08100000:
            reg = "flash"
        elif 0x20000000 <= a < 0x20030000:
            reg = "ram"
        else:
            continue
        if name.startswith(".data"):
            reg = "data"     # contado depois nas duas memórias
        # grupo pelo arquivo-objeto
        if "libtensorflow-microlite" in obj:
            g = "tflm"
        elif "/models/" in obj:
            g = "model"
        elif re.search(r"lib(c_nano|m|gcc|nosys|g_nano)\.a|libgloss|libstdc", obj):
            g = "toolchain"
        else:
            g = "app"
        out[g][reg] += s
        # a arena é um .bss de main.o; separa do restante da aplicação
        if g == "app" and "main.o" in obj and name.startswith(".bss._ZL7g_arena"):
            out["arena"]["ram"] += s
            out["app"]["ram"] -= s
    return out


def main():
    for fn in sys.argv[1:]:
        o = parse(fn)
        print("==", fn.replace("\\", "/").split("/")[-1])
        for g in ["tflm", "model", "arena", "app", "toolchain"]:
            c = o[g]
            print(f"  {g:10s} flash={c['flash'] + c['data']:7d}  ram={c['ram'] + c['data']:7d}")


if __name__ == "__main__":
    main()
