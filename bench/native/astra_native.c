/*
 * Native kernels for the ASTRA benchmark (single thread, exact arithmetic mod q = 2^32).
 * uint32 arithmetic wraps, so every result equals the NumPy reference in astra_bench.py bit for bit.
 * Build (Windows MinGW-w64 / GCC):
 *   gcc -O3 -march=native -static-libgcc -shared -o astra_native.dll astra_native.c
 * Build (Linux / macOS):
 *   gcc -O3 -march=native -shared -fPIC -o astra_native.so astra_native.c
 */
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#define CB 1024                          /* column block: B x CB accumulators stay in L2 */

/* ans[w] = qu[k] * D[k x w] mod 2^32, D holds centred Z_p symbols as int8 (S1 LWE answer). */
EXPORT void s1_matvec(uint32_t *ans, const uint32_t *qu, const int8_t *D, int64_t k, int64_t w) {
    memset(ans, 0, (size_t)w * sizeof(uint32_t));
    for (int64_t i = 0; i < k; i++) {
        const uint32_t q = qu[i];
        const int8_t *row = D + i * w;
        for (int64_t j = 0; j < w; j++)
            ans[j] += q * (uint32_t)(int32_t)row[j];
    }
}

/* ANS[B x w] = QU[B x k] * D[k x w] mod 2^32 (S1 answers a batch of B queries, reading D once). */
EXPORT void s1_matmat(uint32_t *ANS, const uint32_t *QU, const int8_t *D, int64_t B, int64_t k, int64_t w) {
    memset(ANS, 0, (size_t)(B * w) * sizeof(uint32_t));
    for (int64_t c0 = 0; c0 < w; c0 += CB) {
        const int64_t c1 = c0 + CB < w ? c0 + CB : w;
        for (int64_t i = 0; i < k; i++) {
            const int8_t *row = D + i * w;
            for (int64_t b = 0; b < B; b++) {
                const uint32_t q = QU[b * k + i];
                uint32_t *acc = ANS + b * w;
                for (int64_t j = c0; j < c1; j++)
                    acc[j] += q * (uint32_t)(int32_t)row[j];
            }
        }
    }
}

/* out[c] = s[n] * M[n x c] mod 2^32 (S2 pack: v = sA and z = s M_hint). */
EXPORT void u32_vecmat(uint32_t *out, const uint32_t *s, const uint32_t *M, int64_t n, int64_t c) {
    memset(out, 0, (size_t)c * sizeof(uint32_t));
    for (int64_t i = 0; i < n; i++) {
        const uint32_t si = s[i];
        const uint32_t *row = M + i * c;
        for (int64_t j = 0; j < c; j++)
            out[j] += si * row[j];
    }
}

/* OUT[B x c] = S[B x n] * M[n x c] mod 2^32 (S2 computes a batch of B packs, reading M once). */
EXPORT void u32_matmat(uint32_t *OUT, const uint32_t *S, const uint32_t *M, int64_t B, int64_t n, int64_t c) {
    memset(OUT, 0, (size_t)(B * c) * sizeof(uint32_t));
    for (int64_t c0 = 0; c0 < c; c0 += CB) {
        const int64_t c1 = c0 + CB < c ? c0 + CB : c;
        for (int64_t i = 0; i < n; i++) {
            const uint32_t *row = M + i * c;
            for (int64_t b = 0; b < B; b++) {
                const uint32_t si = S[b * n + i];
                uint32_t *acc = OUT + b * c;
                for (int64_t j = c0; j < c1; j++)
                    acc[j] += si * row[j];
            }
        }
    }
}