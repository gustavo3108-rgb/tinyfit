/* =============================================================================
 * TinyFit - interface mínima da placa (NUCLEO-F411RE), implementada em board.c.
 * Para portar o benchmark para outra placa, basta reimplementar estas funções.
 * ============================================================================= */
#ifndef BOARD_H
#define BOARD_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Configura relógio (100 MHz), cache/wait states da Flash, USART2 e contador de ciclos. */
void board_init(void);

/* Envia um caractere pela USART2 (espera o registrador de transmissão esvaziar). */
void uart_putc(char c);

/* Envia uma string terminada em '\0'; converte '\n' em "\r\n". */
void uart_puts(const char *s);

/* Espera o último caractere sair fisicamente da USART (Transmission Complete). */
void uart_flush(void);

/* Valor atual do contador de ciclos DWT->CYCCNT (32 bits; estoura a cada ~43 s a 100 MHz).
 * Meça intervalos como (fim - início) com aritmética sem sinal. */
uint32_t cycles_now(void);

/* Espera ocupada de n ciclos de CPU (100 000 ciclos = 1 ms a 100 MHz). */
void delay_cycles(uint32_t n);

#ifdef __cplusplus
}
#endif
#endif
