/* Optional benchmark adapter for M4RI. The decoder passes [b | A] in
   little-endian packed rows. Echelonize [A | b] without computing RREF. */
#include <intrin.h>
#include <stdint.h>
#include <string.h>
#include <m4ri/echelonform.h>
#include "../src/frobeniusrs/native/row_buffer.h"

static int echelon(mzd_t *a, word *solution, int four);

static int run(const word *matrix, int count, int variables, int stride,
               word *solution, int four) {
    memset(solution, 0, sizeof(word) * stride);
    solution[0] = 1;
    if (!count) return 0;
    mzd_t *a = mzd_init(count, variables + 1);
    if (!a) return -3;
    for (int r = 0; r < count; ++r) {
        const word *src = matrix + (size_t)r * stride;
        word *dst = mzd_row(a, r);
        for (int j = 0; j < stride - 1; ++j)
            dst[j] = (src[j] >> 1) | (src[j + 1] << 63);
        dst[stride - 1] = src[stride - 1] >> 1;
        mzd_write_bit(a, r, variables, (int)(src[0] & 1));
    }
    int result = echelon(a, solution, four);
    mzd_free(a);
    return result;
}

static int echelon(mzd_t *a, word *solution, int four) {
    int variables = a->ncols - 1, stride = (variables + 64) / 64;
    int rank = four ? mzd_echelonize_m4ri(a, 0, 0) : mzd_echelonize(a, 0);
    /* Solve in M4RI column order; a pivot in the RHS means 0 = 1.
       Non-pivot variables are zero. Include RHS in each parity dot product. */
    memset(solution, 0, sizeof(word) * stride);
    solution[variables >> 6] = (word)1 << (variables & 63);
    for (int r = rank - 1; r >= 0; --r) {
        const word *row = mzd_row(a, r);
        int j = 0;
        while (j < stride && !row[j]) ++j;
        unsigned long bit;
        if (j == stride || !_BitScanForward64(&bit, row[j])) {
            return -3;
        }
        if (64 * j + (int)bit == variables) {
            return -1;
        }
        word parity = 0;
        for (int k = j; k < stride; ++k) parity ^= row[k] & solution[k];
        solution[j] |= (__popcnt64(parity) & 1) << bit;
    }
    for (int j = stride - 1; j > 0; --j)
        solution[j] = (solution[j] << 1) | (solution[j - 1] >> 63);
    solution[0] = (solution[0] << 1) | 1;
    solution[variables >> 6] &= ~(word)0 >> (63 - (variables & 63));
    return rank;
}

static void *create(int rows, int variables, word **data, int *stride) {
    mzd_t *a = mzd_init(rows, variables + 1);
    if (a) {
        *data = mzd_row(a, 0);
        *stride = (int)a->rowstride;
    }
    return a;
}

static int solve_direct(void *a, word *solution) {
    return echelon(a, solution, 1);
}

static void release(void *a) { mzd_free(a); }

__declspec(dllexport) const RowBuffer *direct_four(void) {
    static const RowBuffer api = {create, solve_direct, release};
    return &api;
}

__declspec(dllexport) int solve_auto(word *matrix, int m, int n, int stride,
                                    int *pivots, word *solution) {
    return run(matrix, m, n, stride, solution, 0);
}

__declspec(dllexport) int solve_four(word *matrix, int m, int n, int stride,
                                    int *pivots, word *solution) {
    return run(matrix, m, n, stride, solution, 1);
}
