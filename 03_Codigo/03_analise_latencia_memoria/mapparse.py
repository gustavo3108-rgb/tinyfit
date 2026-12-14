"""
TinyFit - Memória VERIFICADA: soma o .map de um firmware X-CUBE-AI por componente.

Para que serve (Seção 6.4 e Tabela 6 do artigo)
-----------------------------------------------
O X-CUBE-AI estima a Flash e a RAM de cada rede (relatório "analyze"). Para
conferir a estimativa, compilamos firmwares com uma rede só no STM32CubeIDE e
lemos o arquivo .map gerado pelo linker (GNU ld). Este script soma, para cada
arquivo-objeto (.o ou membro de biblioteca .a), os bytes de cada tipo de seção
e agrupa em:

  runtime_lib   biblioteca do runtime X-CUBE-AI (NetworkRuntime*.a): os kernels
  net:<arq>     código e pesos da rede gerados pelo CubeMX (<rede>.c, <rede>_data.c)
  toolchain     libc, libm e libgcc
  app+hal+other aplicação de validação, HAL da ST, startup etc.

Para cada grupo imprime um dicionário {tipo de seção: bytes}:
  text = código (Flash), rodata = constantes (Flash),
  data = variáveis inicializadas (ocupam Flash E RAM),
  bss  = variáveis zeradas (RAM).

Uso
---
    python mapparse.py ..\\..\\04_Resultados\\02_memoria_verificada_map\\*.map

Limitações
----------
- Endereços de Flash 0x08000000-0x080FFFFF e de RAM 0x20000000-0x2002FFFF
  (STM32F411). Para outro MCU, ajuste os limites em parse().
- Os nomes dos grupos dependem da estrutura de pastas do projeto CubeMX
  (X-CUBE-AI/App/, Middlewares/.../NetworkRuntime*.a).
"""
import re
import sys
import collections


def parse(fn):
    """Lê o .map e devolve {arquivo-objeto: Counter({tipo de seção: bytes})}.

    O GNU ld escreve cada seção de entrada numa linha
        " .text.func  0x08001234  0x120 caminho/arquivo.o"
    ou, quando o nome é longo, em duas linhas
        " .text.um_nome_muito_longo"
        "             0x08001234  0x120 caminho/arquivo.o"
    Os dois formatos são tratados.
    """
    t = open(fn, errors="replace").read()
    mm = t[t.index("Linker script and memory map"):]   # ignora a parte de descartes/símbolos
    out = collections.defaultdict(lambda: collections.Counter())
    lines = mm.split("\n")
    for k, l in enumerate(lines):
        m = re.match(r"^ (\.[^\s]+)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+)$", l)
        if not m:
            # formato em duas linhas: nome numa linha, endereço/tamanho/objeto na seguinte
            m2 = re.match(r"^ (\.[^\s]+)$", l)
            if m2 and k + 1 < len(lines):
                m3 = re.match(r"^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+)$", lines[k + 1])
                if m3:
                    m = (m2.group(1), m3.group(1), m3.group(2), m3.group(3))
                else:
                    continue
            else:
                continue
        else:
            m = m.groups()
        name, addr, size, obj = m
        addr = int(addr, 16)
        size = int(size, 16)
        if size == 0 or addr == 0:      # seções vazias ou descartadas
            continue
        if name.startswith((".debug", ".comment", ".ARM.attributes")):
            continue                    # informação de depuração: não vai para o chip
        # região física (informativo; a classificação usada é pelo nome da seção)
        kind = "flash" if 0x08000000 <= addr < 0x08100000 else ("ram" if 0x20000000 <= addr < 0x20030000 else "other")
        cat = ("text" if name.startswith(".text") else
               "rodata" if name.startswith(".rodata") else
               "data" if name.startswith(".data") else
               "bss" if (name.startswith(".bss") or name.startswith("COMMON")) else
               name)
        out[obj][cat] += size
    return out


def main():
    for fn in sys.argv[1:]:
        o = parse(fn)
        print("====", fn.replace("\\", "/").split("/")[-1])
        groups = collections.defaultdict(collections.Counter)
        for obj, c in o.items():
            if "NetworkRuntime" in obj:
                g = "runtime_lib"
            elif "X-CUBE-AI/App/" in obj:
                b = obj.split("/")[-1]
                # arquivos de infraestrutura da aplicação de validação x arquivos da rede
                g = "app:" + b if b.startswith(("ai", "pb_", "lc_", "syscalls")) else "net:" + b
            elif "libc" in obj or "libm" in obj or "libgcc" in obj:
                g = "toolchain"
            else:
                g = "other"
            groups[g] += c
        for g in sorted(groups):
            if g.startswith("net:") or g in ("runtime_lib", "toolchain"):
                print(f"{g:40s}", dict(groups[g]))
        oth = sum((groups[g] for g in groups if g.startswith("app:") or g == "other"), collections.Counter())
        print("app+hal+other", dict(oth))


if __name__ == "__main__":
    main()
