// =============================================================================
// TinyFit - benchmark do TensorFlow Lite Micro (TFLM) na NUCLEO-F411RE (100 MHz)
//
// O que o firmware faz, em laço infinito ("passes"):
//   para cada modelo embutido:
//     1. cria o interpretador e chama AllocateTensors (mede a arena usada);
//     2. faz 1 inferência de aquecimento (não cronometrada);
//     3. faz N_RUNS inferências cronometradas com entradas int8 pseudoaleatórias
//        novas a cada vez, medindo ciclos com o contador DWT;
//     4. imprime uma linha MODEL,... com média, mínimo, máximo e desvio dos ciclos;
//     5. (com -DPROFILE_OPS) imprime o custo médio de cada operador (linhas OP,...).
//   espera 2 s e repete. A linha BEGIN abre cada passe e a linha END o fecha.
//
// Formato da saída serial (USART2, 115200 8N1), uma linha CSV por registro:
//   BEGIN,pass,<n>,runtime,tflm,kernels,<KERN>,clk_hz,100000000,arena_size,<bytes>
//   MODEL,<nome>,model_bytes,<b>,arena_used,<b>,runs,<n>,mean_cyc,<c>,min_cyc,<c>,
//         max_cyc,<c>,std_cyc,<c>,chk,<soma das saídas, só para conferência>
//   OP,<modelo>,<índice>,<tipo do operador>,<ciclos médios>
//   END
// Latência em ms = ciclos / 100000 (relógio de 100 MHz).
//
// Opções de compilação (passadas em EXTRA no Makefile.txt):
//   -DONLY_MODEL=<nome>   embute e executa um modelo só (medir memória pelo .map)
//   -DGRU_SET             embute as 3 GRUs e registra os operadores que elas usam
//   -DOPS_MLP             registra só FULLY_CONNECTED + SOFTMAX
//   -DPROFILE_OPS         ativa o perfil por operador (exige a biblioteca release_with_logs)
//   -DN_RUNS=<n>          inferências cronometradas por modelo (padrão 100)
//   -DARENA_SIZE=<bytes>  tamanho da tensor arena (padrão 96 KiB)
//
// Para usar com outros modelos: gere models/<nome>.cc (array g_<nome> e g_<nome>_len),
// acrescente <nome> nas listas DECL/ENTRY abaixo e em MODELS no Makefile.txt, e
// registre no resolver os operadores que o modelo usa.
// =============================================================================
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cmath>

#include "board.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#ifndef KERNELS_NAME
#define KERNELS_NAME "cmsis_nn"      // definido pelo Makefile (= KERN); só aparece na linha BEGIN
#endif
#ifndef N_RUNS
#define N_RUNS 100                   // inferências cronometradas por modelo
#endif
#ifndef ARENA_SIZE
#define ARENA_SIZE (96 * 1024)       // tensor arena: memória de trabalho do TFLM (ativações etc.)
#endif

// ---- Declaração dos modelos embutidos -------------------------------------
// Cada models/<nome>.cc define:  const uint8_t g_<nome>[]  e  const size_t g_<nome>_len.
// DECL declara esses símbolos; ENTRY cria a entrada {nome, dados, tamanho} da tabela.
// (O par de macros com "_" força a expansão de ONLY_MODEL antes de colar os nomes.)
#define DECL_(n) extern const uint8_t g_##n[]; extern const size_t g_##n##_len;
#define DECL(n) DECL_(n)
#define ENTRY_(n) {#n, g_##n, &g_##n##_len},
#define ENTRY(n) ENTRY_(n)

#ifdef ONLY_MODEL
DECL(ONLY_MODEL)
#elif defined(GRU_SET)
DECL(gru_b1_16x8) DECL(gru_b1_8x16) DECL(gru_manual_16x8)
#else
DECL(mlp_16_8) DECL(mlp_32_16) DECL(mlp_64_32) DECL(mlp_128_64) DECL(mlp_256_128)
DECL(cnn_4_8) DECL(cnn_8_16) DECL(cnn_16_32) DECL(cnn_32_64) DECL(cnn_64_128) DECL(cnn_deep)
#endif

struct ModelEntry { const char* name; const uint8_t* data; const size_t* len; };

// Tabela de modelos executados, na ordem em que aparecem na saída
static const ModelEntry kModels[] = {
#ifdef ONLY_MODEL
  ENTRY(ONLY_MODEL)
#elif defined(GRU_SET)
  ENTRY(gru_b1_16x8) ENTRY(gru_b1_8x16) ENTRY(gru_manual_16x8)
#else
  ENTRY(mlp_16_8) ENTRY(mlp_32_16) ENTRY(mlp_64_32) ENTRY(mlp_128_64) ENTRY(mlp_256_128)
  ENTRY(cnn_4_8) ENTRY(cnn_8_16) ENTRY(cnn_16_32) ENTRY(cnn_32_64) ENTRY(cnn_64_128) ENTRY(cnn_deep)
#endif
};

// Tensor arena única, reaproveitada por todos os modelos (um de cada vez).
// Alinhada a 16 bytes, como o TFLM recomenda.
alignas(16) static uint8_t g_arena[ARENA_SIZE];

// Gerador pseudoaleatório xorshift32: entradas reprodutíveis entre execuções
// (a semente volta a 42 no início de cada passe).
static uint32_t g_rng = 42u;
static inline uint32_t rng_next() {
  g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
  return g_rng;
}

// Imprime uma linha e espera 30 ms, para o terminal do PC não perder caracteres.
// O atraso fica fora da região cronometrada, então não afeta as medições.
static void print_line(const char* s) { uart_puts(s); uart_flush(); delay_cycles(3000000u); /* 30 ms */ }

#ifdef PROFILE_OPS
// ---- Perfil por operador ----------------------------------------------------
// O TFLM chama BeginEvent/EndEvent em volta de cada operador durante Invoke()
// (só na biblioteca compilada com BUILD_TYPE=release_with_logs).
// Guardamos o rótulo (tipo do operador) e a duração em ciclos de cada evento.
class CycleProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMax = 400;   // máx. de operadores por inferência (a GRU explícita tem 322)
  const char* tag[kMax];             // rótulo do evento (ex.: "CONV_2D")
  uint32_t t0[kMax];                 // ciclo de início
  uint32_t acc[kMax];                // duração em ciclos
  int n = 0;                         // eventos registrados na inferência atual
  void Reset() { n = 0; }
  uint32_t BeginEvent(const char* t) override {
    if (n >= kMax) return kMax - 1;  // estourou: sobrescreve o último (não deve ocorrer)
    tag[n] = t; t0[n] = cycles_now(); return (uint32_t)n++;
  }
  void EndEvent(uint32_t h) override { acc[h] = cycles_now() - t0[h]; }
};
static CycleProfiler g_prof;
#endif

// Executa o benchmark completo de um modelo e imprime os resultados.
static void run_model(const ModelEntry& m) {
  char buf[200];
  const tflite::Model* model = tflite::GetModel(m.data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    snprintf(buf, sizeof(buf), "ERROR,%s,schema\n", m.name); print_line(buf); return;
  }

  // ---- Resolver: só os operadores registrados entram no binário -------------
  // MicroMutableOpResolver<N> aceita até N operadores. Registrar só o necessário
  // reduz a Flash. Os resolvers são estáticos e registrados uma vez.
#ifdef OPS_MLP
  static tflite::MicroMutableOpResolver<2> resolver;
  static bool init = false;
  if (!init) { resolver.AddFullyConnected(); resolver.AddSoftmax(); init = true; }
#else
#ifdef GRU_SET
  // Operadores das três GRUs (desenroladas e explícita)
  static tflite::MicroMutableOpResolver<11> resolver;
  static bool init = false;
  if (!init) {
    resolver.AddFullyConnected(); resolver.AddLogistic(); resolver.AddTanh(); resolver.AddMul();
    resolver.AddAdd(); resolver.AddSub(); resolver.AddSplit(); resolver.AddSplitV();
    resolver.AddUnpack(); resolver.AddReshape(); resolver.AddStridedSlice();
    init = true;
  }
#else
  // Operadores das MLPs e CNNs 1D (a Conv1D vira EXPAND_DIMS + CONV_2D + RESHAPE;
  // o global average pooling vira MEAN)
  static tflite::MicroMutableOpResolver<7> resolver;
  static bool init = false;
  if (!init) {
    resolver.AddFullyConnected(); resolver.AddSoftmax(); resolver.AddConv2D();
    resolver.AddMaxPool2D(); resolver.AddMean(); resolver.AddReshape(); resolver.AddExpandDims();
    init = true;
  }
#endif
#endif

  // ---- Interpretador e alocação dos tensores na arena ----
  tflite::MicroInterpreter interp(model, resolver, g_arena, ARENA_SIZE);
  if (interp.AllocateTensors() != kTfLiteOk) {
    snprintf(buf, sizeof(buf), "ERROR,%s,allocate\n", m.name); print_line(buf); return;
  }
  TfLiteTensor* in = interp.input(0);
  TfLiteTensor* out = interp.output(0);
  const size_t in_bytes = in->bytes;   // entrada int8: 1 byte por elemento

  // Aquecimento (não cronometrado): a primeira execução pode incluir inicializações
  for (size_t i = 0; i < in_bytes; ++i) in->data.int8[i] = (int8_t)(rng_next() & 0xFF);
  interp.Invoke();

  // ---- N_RUNS inferências cronometradas ----
  // Só Invoke() fica entre as leituras do contador; preencher a entrada fica de fora.
  uint32_t cmin = 0xFFFFFFFFu, cmax = 0;
  double sum = 0.0, sum2 = 0.0;
  int32_t chk = 0;   // soma das saídas: evita que o compilador elimine o trabalho e serve de conferência
  for (int r = 0; r < N_RUNS; ++r) {
    for (size_t i = 0; i < in_bytes; ++i) in->data.int8[i] = (int8_t)(rng_next() & 0xFF);
    const uint32_t t0 = cycles_now();
    const TfLiteStatus st = interp.Invoke();
    const uint32_t dt = cycles_now() - t0;   // subtração sem sinal: tolera o estouro do contador
    if (st != kTfLiteOk) {
      snprintf(buf, sizeof(buf), "ERROR,%s,invoke\n", m.name); print_line(buf); return;
    }
    if (dt < cmin) cmin = dt;
    if (dt > cmax) cmax = dt;
    sum += dt; sum2 += (double)dt * dt;
    for (size_t k = 0; k < out->bytes; ++k) chk += out->data.int8[k];
  }
  const double mean = sum / N_RUNS;
  double var = sum2 / N_RUNS - mean * mean;   // variância populacional
  if (var < 0) var = 0;                        // proteção contra arredondamento
  snprintf(buf, sizeof(buf),
           "MODEL,%s,model_bytes,%u,arena_used,%u,runs,%d,mean_cyc,%lu,min_cyc,%lu,max_cyc,%lu,std_cyc,%lu,chk,%ld\n",
           m.name, (unsigned)*m.len, (unsigned)interp.arena_used_bytes(), N_RUNS,
           (unsigned long)(mean + 0.5), (unsigned long)cmin, (unsigned long)cmax,
           (unsigned long)(sqrt(var) + 0.5), (long)chk);
  print_line(buf);

#ifdef PROFILE_OPS
  // ---- Perfil por operador ----
  // Usa um segundo interpretador com o profiler ligado, para que o custo do perfil
  // não contamine a medição acima. Média de PROF_RUNS inferências após 1 aquecimento.
  {
    const int PROF_RUNS = 10;
    tflite::MicroInterpreter pint(model, resolver, g_arena, ARENA_SIZE, nullptr, &g_prof);
    if (pint.AllocateTensors() != kTfLiteOk) return;
    TfLiteTensor* pin = pint.input(0);
    static uint64_t sum_op[CycleProfiler::kMax];   // estático: grande demais para a pilha
    for (int k = 0; k < CycleProfiler::kMax; ++k) sum_op[k] = 0;
    int nops = 0;
    for (int r = 0; r < PROF_RUNS + 1; ++r) {
      for (size_t i = 0; i < pin->bytes; ++i) pin->data.int8[i] = (int8_t)(rng_next() & 0xFF);
      g_prof.Reset();
      pint.Invoke();
      if (r == 0) continue;  // aquecimento
      nops = g_prof.n;
      for (int k = 0; k < nops; ++k) sum_op[k] += g_prof.acc[k];
    }
    for (int k = 0; k < nops; ++k) {
      snprintf(buf, sizeof(buf), "OP,%s,%d,%s,%lu\n", m.name, k, g_prof.tag[k],
               (unsigned long)(sum_op[k] / PROF_RUNS));
      print_line(buf);
    }
  }
#endif
}

int main() {
  board_init();              // relógio de 100 MHz, USART2, contador DWT
  delay_cycles(50000000u);   // 0,5 s para o terminal do PC se conectar
  for (uint32_t pass = 1;; ++pass) {
    char buf[120];
    snprintf(buf, sizeof(buf), "BEGIN,pass,%lu,runtime,tflm,kernels,%s,clk_hz,%lu,arena_size,%u\n",
             (unsigned long)pass, KERNELS_NAME, (unsigned long)100000000u, (unsigned)ARENA_SIZE);
    print_line(buf);
    g_rng = 42u;             // mesmas entradas em todos os passes
    for (const ModelEntry& m : kModels) run_model(m);
    print_line("END\n");
    uart_flush();
    delay_cycles(200000000u);  // 2 s entre passes
  }
}
