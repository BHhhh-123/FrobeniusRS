#pragma once
#include <stdint.h>

/* A binary solver can lend its native [A | b] storage to the equation builder.
   The returned solution still uses bit 0 = 1, bits 1..n = variables. */
typedef struct {
    void *(*create)(int rows, int variables, uint64_t **data, int *stride);
    int (*solve)(void *buffer, uint64_t *solution);
    void (*release)(void *buffer);
} RowBuffer;
