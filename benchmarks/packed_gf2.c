/* x64 packed GF(2) reference. Build with MSVC /O2 /arch:AVX2. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef uint64_t word;

static uint32_t multiply(uint32_t a, uint32_t b, uint32_t modulus, uint32_t high) {
    uint32_t result = 0;
    while (b) {
        if (b & 1) result ^= a;
        b >>= 1;
        a <<= 1;
        if (a & high) a ^= modulus;
    }
    return result;
}

EXPORT void parity(word *checks, int stride, int n, int redundancy, int degree,
                   uint32_t modulus, const uint32_t *nodes,
                   uint32_t *weights, const uint32_t *bases) {
    uint32_t high = 1u << degree;
    for (int k = 0; k < redundancy; ++k) {
        word *block = checks + (size_t)k * degree * stride;
        for (int i = 0; i < n; ++i) {
            for (int b = 0; b < degree; ++b) {
                int index = i * degree + b;
                uint32_t value = multiply(weights[i], bases[index], modulus, high);
                while (value) {
                    unsigned long bit;
                    _BitScanForward(&bit, value);
                    block[(size_t)bit * stride + index/64] |= (word)1 << (index % 64);
                    value &= value - 1;
                }
            }
            if (k+1 < redundancy) weights[i] = multiply(weights[i], nodes[i], modulus, high);
        }
    }
}

EXPORT void restrict_columns(const word *checks, int count, int width,
                             const word *unknown, const word *observed,
                             word *matrix, int stride) {
    for (int r = 0; r < count; ++r) {
        word *row = matrix + (size_t)r * stride;
        const word *source = checks + (size_t)r * width;
        word syndrome = 0;
        int out = 1;
        for (int j = 0; j < width; ++j) {
            syndrome ^= source[j] & observed[j];
            if (!unknown[j]) continue;
            int length = (int)__popcnt64(unknown[j]);
            int bit = out & 63, index = out >> 6;
            word extracted = _pext_u64(source[j], unknown[j]);
            row[index] |= extracted << bit;
            if (bit + length > 64) row[index+1] |= extracted >> (64-bit);
            out += length;
        }
        row[0] |= __popcnt64(syndrome) & 1;
    }
}

static void xor_tail(word *restrict out, const word *restrict in, int length) {
    int w = 0;
    for (; w+3 < length; w += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(out+w));
        __m256i y = _mm256_loadu_si256((const __m256i *)(in+w));
        _mm256_storeu_si256((__m256i *)(out+w), _mm256_xor_si256(x, y));
    }
    for (; w < length; ++w) out[w] ^= in[w];
}

EXPORT int solve(word *matrix, int count, int variables, int stride,
                 int *pivots, word *solution) {
    int rank = 0;
    for (int c = variables; c > 0 && rank < count; --c) {
        word bit = (word)1 << (c & 63);
        int k = c >> 6;
        int p = rank;
        while (p < count && !(matrix[(size_t)p*stride+k] & bit)) ++p;
        if (p == count) continue;
        word *pivot = matrix + (size_t)rank * stride;
        if (p != rank) {
            word *other = matrix + (size_t)p * stride;
            for (int w = 0; w <= k; ++w) {
                word temporary = pivot[w]; pivot[w] = other[w]; other[w] = temporary;
            }
        }
        for (int i = rank+1; i < count; ++i) {
            word *row = matrix + (size_t)i * stride;
            if (row[k] & bit) xor_tail(row, pivot, k+1);
        }
        pivots[rank++] = c;
    }
    for (int i = rank; i < count; ++i) if (matrix[(size_t)i*stride] & 1) return -1;
    solution[0] = 1;
    for (int i = rank-1; i >= 0; --i) {
        int c = pivots[i];
        word value = 0;
        const word *row = matrix + (size_t)i * stride;
        for (int w = 0; w <= (c >> 6); ++w) value ^= row[w] & solution[w];
        solution[c >> 6] |= (__popcnt64(value) & 1) << (c & 63);
    }
    return rank;
}
