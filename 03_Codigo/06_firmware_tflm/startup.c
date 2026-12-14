/* =============================================================================
 * TinyFit - código de partida mínimo do STM32F411 (sem o startup .s da ST).
 *
 * Contém a tabela de vetores de interrupção e o Reset_Handler, que:
 *   1. copia as variáveis inicializadas (.data) da Flash para a RAM;
 *   2. zera as variáveis não inicializadas (.bss);
 *   3. liga a FPU antes de qualquer construtor estático (C++ pode usar float);
 *   4. chama os construtores estáticos (__libc_init_array) e depois main().
 * Os símbolos _sidata, _sdata, _edata, _sbss, _ebss e _estack vêm do linker
 * script stm32f411.ld. Todas as interrupções caem em Default_Handler (laço
 * infinito): o benchmark não usa interrupções.
 * ============================================================================= */
#include <stdint.h>
extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern int main(void);
extern void __libc_init_array(void);

/* _init/_fini vazios: exigidos pela newlib ao rodar sem os arquivos de startup padrão */
void _init(void) {}
void _fini(void) {}

/* Destino de toda interrupção não tratada: trava aqui (fácil de ver no depurador) */
void Default_Handler(void) { while (1) {} }

void Reset_Handler(void) {
  uint32_t *src = &_sidata, *dst = &_sdata;
  while (dst < &_edata) *dst++ = *src++;          /* .data: Flash -> RAM */
  for (dst = &_sbss; dst < &_ebss;) *dst++ = 0;   /* .bss: zera */
  /* liga a FPU (CPACR: CP10/CP11 com acesso total) antes de qualquer construtor estático */
  *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);
  __libc_init_array();                            /* construtores C++ estáticos */
  main();
  while (1) {}
}

/* Exceções do núcleo: aliases fracos para Default_Handler (podem ser redefinidos) */
void NMI_Handler(void) __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void MemManage_Handler(void) __attribute__((weak, alias("Default_Handler")));
void BusFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void UsageFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void SVC_Handler(void) __attribute__((weak, alias("Default_Handler")));
void PendSV_Handler(void) __attribute__((weak, alias("Default_Handler")));
void SysTick_Handler(void) __attribute__((weak, alias("Default_Handler")));

/* Tabela de vetores: 16 entradas do núcleo Cortex-M + 86 interrupções do STM32F411
 * (as do periférico ficam zeradas). Posição 0 = pilha inicial, 1 = Reset_Handler. */
__attribute__((section(".isr_vector"), used))
const void *const g_vectors[16 + 86] = {
  &_estack, Reset_Handler, NMI_Handler, HardFault_Handler, MemManage_Handler,
  BusFault_Handler, UsageFault_Handler, 0, 0, 0, 0, SVC_Handler, 0, 0,
  PendSV_Handler, SysTick_Handler,
};

/* Símbolo exigido pelo C++ para destrutores estáticos; sem atexit no bare-metal */
void *__dso_handle = 0;
