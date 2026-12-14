/* =============================================================================
 * TinyFit - linker script do STM32F411RE (512 KB de Flash, 128 KB de RAM).
 *
 * Mapa:
 *   FLASH 0x08000000: vetores, código (.text), constantes (.rodata, inclui os
 *                     modelos .tflite), tabelas de exceção/construtores e a
 *                     cópia inicial de .data
 *   RAM   0x20000000: .data, .bss (inclui a tensor arena g_arena) e 8 KB
 *                     reservados para a pilha, que cresce a partir do fim da RAM
 * Os símbolos _sidata/_sdata/_edata/_sbss/_ebss/_estack são usados em startup.c.
 * Se a RAM não comportar .bss + pilha, o linker acusa "region RAM overflowed":
 * reduza ARENA_SIZE em main.cc.
 * ============================================================================= */
ENTRY(Reset_Handler)
MEMORY {
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 512K
  RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}
_estack = ORIGIN(RAM) + LENGTH(RAM);
_Min_Stack_Size = 0x2000;   /* 8 KB de pilha garantidos */
SECTIONS {
  .isr_vector : { KEEP(*(.isr_vector)) } > FLASH
  .text : { *(.text*) *(.glue_7) *(.glue_7t) KEEP(*(.init)) KEEP(*(.fini)) } > FLASH
  .rodata : { . = ALIGN(16); *(.rodata*) . = ALIGN(4); } > FLASH
  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > FLASH
  .preinit_array : { PROVIDE_HIDDEN(__preinit_array_start = .); KEEP(*(.preinit_array*)) PROVIDE_HIDDEN(__preinit_array_end = .); } > FLASH
  .init_array : { PROVIDE_HIDDEN(__init_array_start = .); KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array*)) PROVIDE_HIDDEN(__init_array_end = .); } > FLASH
  .fini_array : { PROVIDE_HIDDEN(__fini_array_start = .); KEEP(*(SORT(.fini_array.*))) KEEP(*(.fini_array*)) PROVIDE_HIDDEN(__fini_array_end = .); } > FLASH
  _sidata = LOADADDR(.data);
  .data : { . = ALIGN(4); _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : { . = ALIGN(4); _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; PROVIDE(end = .); PROVIDE(_end = .); } > RAM
  /* reserva a pilha no fim da RAM; falha na ligação se não couber */
  ._stack (NOLOAD) : { . = ALIGN(8); . = . + _Min_Stack_Size; . = ALIGN(8); } > RAM
}
