/* =============================================================================
 * TinyFit - suporte mínimo à placa NUCLEO-F411RE, sem HAL (acesso direto aos registradores).
 *
 * Configuração (igual à do firmware de validação do X-CUBE-AI, para comparar runtimes
 * nas mesmas condições):
 *   - Relógio: HSI 16 MHz -> PLL (M=8, N=100, P=2) -> SYSCLK 100 MHz
 *   - Flash: 3 wait states + prefetch + caches de instrução e dados (ART accelerator)
 *   - Barramentos: AHB 100 MHz, APB1 50 MHz, APB2 100 MHz
 *   - USART2 em PA2 (TX) / PA3 (RX), 115200 8N1: é a porta COM virtual do ST-LINK
 *   - Contador de ciclos DWT ligado (usado para cronometrar as inferências)
 *
 * Com -DSIM, board_init só liga a FPU e a USART2 e delay_cycles não espera nada:
 * serve para rodar no emulador QEMU (máquina netduinoplus2), que não modela o PLL.
 * Para outra placa STM32F4, ajuste o PLL, os pinos e o BRR da USART.
 * ============================================================================= */
#include "stm32f411xe.h"
#include "board.h"

/* Frequência atual do núcleo (o CMSIS espera esta variável global). */
uint32_t SystemCoreClock = 16000000u;

void board_init(void) {
#ifdef SIM
  SCB->CPACR |= (0xFu << 20);
  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN; RCC->APB1ENR |= RCC_APB1ENR_USART2EN;
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;
  return;
#endif
  /* FPU: libera o coprocessador de ponto flutuante (CP10/CP11, acesso total) */
  SCB->CPACR |= (0xFu << 20);
  __DSB(); __ISB();

  /* Regulador em "voltage scale 1": necessário para rodar a 100 MHz */
  RCC->APB1ENR |= RCC_APB1ENR_PWREN;
  (void)RCC->APB1ENR;
  PWR->CR = (PWR->CR & ~PWR_CR_VOS) | PWR_CR_VOS;

  /* Oscilador interno de 16 MHz (HSI) */
  RCC->CR |= RCC_CR_HSION;
  while (!(RCC->CR & RCC_CR_HSIRDY)) {}

  /* PLL a partir do HSI: 16/M=2 MHz -> x N = 200 MHz (VCO) -> /P = 100 MHz (SYSCLK); Q=7 (USB, não usado).
     O PLL precisa estar desligado para ser reconfigurado. PLLP=0 no registrador significa P=2. */
  RCC->CR &= ~RCC_CR_PLLON;
  while (RCC->CR & RCC_CR_PLLRDY) {}
  RCC->PLLCFGR = (8u << RCC_PLLCFGR_PLLM_Pos) | (100u << RCC_PLLCFGR_PLLN_Pos) |
                 (0u << RCC_PLLCFGR_PLLP_Pos) | (7u << RCC_PLLCFGR_PLLQ_Pos);
  RCC->CR |= RCC_CR_PLLON;
  while (!(RCC->CR & RCC_CR_PLLRDY)) {}

  /* Flash: 3 wait states (obrigatório a 100 MHz / 3,3 V), prefetch e caches I/D ligados */
  FLASH->ACR = FLASH_ACR_LATENCY_3WS | FLASH_ACR_PRFTEN | FLASH_ACR_ICEN | FLASH_ACR_DCEN;
  while ((FLASH->ACR & FLASH_ACR_LATENCY) != FLASH_ACR_LATENCY_3WS) {}

  /* Divisores: AHB /1, APB1 /2 (máx. 50 MHz), APB2 /1; depois troca o SYSCLK para o PLL */
  RCC->CFGR = RCC_CFGR_HPRE_DIV1 | RCC_CFGR_PPRE1_DIV2 | RCC_CFGR_PPRE2_DIV1 | RCC_CFGR_SW_PLL;
  while ((RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_PLL) {}
  SystemCoreClock = 100000000u;

  /* USART2 em PA2 (TX) / PA3 (RX): modo função alternativa (MODER=2), AF7 */
  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
  RCC->APB1ENR |= RCC_APB1ENR_USART2EN;
  (void)RCC->APB1ENR;
  GPIOA->MODER = (GPIOA->MODER & ~(GPIO_MODER_MODER2 | GPIO_MODER_MODER3)) |
                 (2u << GPIO_MODER_MODER2_Pos) | (2u << GPIO_MODER_MODER3_Pos);
  GPIOA->AFR[0] = (GPIOA->AFR[0] & ~(0xFFu << 8)) | (7u << 8) | (7u << 12);
  USART2->BRR = 434u; /* baud = PCLK1 / BRR = 50 MHz / 434 = 115 207 (erro 0,006%) */
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;

  /* Contador de ciclos DWT: liga o bloco de trace (TRCENA), zera e habilita CYCCNT */
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

/* Espera o registrador de dados esvaziar (TXE) e escreve o próximo byte. */
void uart_putc(char c) {
  while (!(USART2->SR & USART_SR_TXE)) {}
  USART2->DR = (uint8_t)c;
}

/* Envia a string; cada '\n' vira "\r\n" para terminais Windows. */
void uart_puts(const char *s) {
  while (*s) {
    if (*s == '\n') uart_putc('\r');
    uart_putc(*s++);
  }
}

/* Espera a transmissão terminar de fato (flag TC), não só o buffer esvaziar. */
void uart_flush(void) {
  while (!(USART2->SR & USART_SR_TC)) {}
}

/* Leitura do contador de ciclos (1 ciclo = 10 ns a 100 MHz). */
uint32_t cycles_now(void) { return DWT->CYCCNT; }

/* Espera ocupada baseada no DWT; a subtração sem sinal tolera o estouro do contador. */
void delay_cycles(uint32_t n) {
#ifdef SIM
  (void)n; return;
#endif
  uint32_t t0 = DWT->CYCCNT;
  while ((uint32_t)(DWT->CYCCNT - t0) < n) {}
}
