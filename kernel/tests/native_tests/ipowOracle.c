/* ipowOracle.c — checked integer power and factorial in C against today's C++
 * templates (EV_numeric.hpp), at every integer width.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Dual mode (kernel-c-exit-plan.md Phase 5): `ref` is ref_ipow.cpp (the C++
 * templates, MathError caught into EV_NUM_OVERFLOW), `impl` is EV_numeric_native.c.
 * Integer `^` and postfix `!` lower to these, so a difference is a program that
 * computes a different number, or panics where the other does not, depending on
 * which backend built it.
 *
 * Every (base, exponent) and n is checked against a NAIVE reference written here:
 * repeated checked multiplication, a different algorithm from the squaring under
 * test. For |base| >= 2 the partial products only grow in magnitude, so the naive
 * loop overflows exactly when the true power does, and squaring computes a square
 * only when a later bit uses it — so the two must agree on value AND on overflow.
 * The named factorial overflow points are pinned besides (13! for int32, 21! for
 * int64, 34! for int128, 35! for uint128, ...).
 *
 * The functions are declared here, NOT taken from EV_numeric_native.h, whose C99
 * inline bodies would let the ref build inline the C version and test nothing.
 */
#include <stdint.h>
#include <string.h>

#include "ev_oracle.h"

#define EV_NUM_OK 0
#define EV_NUM_OVERFLOW 1

typedef __int128 i128;
typedef unsigned __int128 u128;

static void fmt_u128(u128 v, char *out) {
    char t[48];
    int k = 0;
    do { t[k++] = (char)('0' + (int)(v % 10)); v /= 10; } while (v != 0);
    for (int i = 0; i < k; ++i) { out[i] = t[k - 1 - i]; }
    out[k] = '\0';
}
static void fmt_i128(i128 v, char *out) {
    if (v < 0) { out[0] = '-'; fmt_u128((u128)0 - (u128)v, out + 1); }
    else { fmt_u128((u128)v, out); }
}

/* One block per width: prototypes, the naive reference, and the sweep. `S` is 1 for
   a signed type. */
#define EV_IPOW_WIDTH(sfx, T, S, TMIN, TMAX, FMT)                                         \
    int ev_ipow_##sfx(T b, T e, T *out);                                                   \
    int ev_factorial_##sfx(T n, T *out);                                                   \
    static int naive_pow_##sfx(T b, T e, T *out) {                                         \
        T r = 1;                                                                           \
        if (e <= 0) { *out = 1; return EV_NUM_OK; }                                        \
        if (b == 0 || b == 1) { *out = b; return EV_NUM_OK; }                              \
        if (S && b == (T)-1) { *out = (e & 1) ? (T)-1 : (T)1; return EV_NUM_OK; }          \
        for (T i = 0; i < e; ++i) {                                                        \
            if (__builtin_mul_overflow(r, b, &r)) { return EV_NUM_OVERFLOW; }              \
        }                                                                                  \
        *out = r;                                                                          \
        return EV_NUM_OK;                                                                  \
    }                                                                                      \
    static int naive_fact_##sfx(T n, T *out) {                                             \
        T r = 1;                                                                           \
        for (T i = 2; i <= n; ++i) {                                                       \
            if (__builtin_mul_overflow(r, i, &r)) { return EV_NUM_OVERFLOW; }              \
        }                                                                                  \
        *out = r;                                                                          \
        return EV_NUM_OK;                                                                  \
    }                                                                                      \
    static void sweep_##sfx(void) {                                                        \
        const T bases[] = {0, 1, 2, 3, 5, 7, 10, 11, 15, 16, 100, (T)(TMAX / 2), (T)(TMAX - 1), \
                           TMAX, (T)(S ? -1 : 4), (T)(S ? -2 : 6), (T)(S ? -3 : 9),        \
                           (T)(S ? -7 : 12), (T)(S ? (TMIN + 1) : 13), (T)(S ? TMIN : 255)}; \
        const T exps[] = {(T)(S ? -5 : 0), (T)(S ? -1 : 0), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,   \
                          10, 11, 12, 13, 15, 16, 17, 20, 30, 31, 32, 33, 40, 62, 63, 64,   \
                          65, 100, 126, 127, (T)(TMAX - 1), TMAX};                          \
        char k[128], v[64];                                                                \
        for (size_t i = 0; i < sizeof bases / sizeof bases[0]; ++i) {                      \
            for (size_t j = 0; j < sizeof exps / sizeof exps[0]; ++j) {                    \
                T b = bases[i], e = exps[j], got = (T)0x5A, want = (T)0x5A;                \
                int st = ev_ipow_##sfx(b, e, &got);                                        \
                int ws = naive_pow_##sfx(b, e, &want);                                     \
                FMT(b, v);                                                                 \
                snprintf(k, sizeof k, "pow." #sfx ".%s.", v);                              \
                FMT(e, v);                                                                 \
                strncat(k, v, sizeof k - strlen(k) - 1);                                   \
                EV_CHECK(st == ws, "%s: status %d, reference %d", k, st, ws);              \
                EV_CHECK(st != EV_NUM_OK || got == want, "%s: value differs", k);          \
                EV_CHECK(st == EV_NUM_OK || got == (T)0x5A, "%s: *out written on overflow", k); \
                if (st == EV_NUM_OK) { FMT(got, v); } else { strcpy(v, "OVERFLOW"); }      \
                EV_OBSERVE(k, "%s", v);                                                    \
            }                                                                              \
        }                                                                                  \
        for (int n = (S ? -3 : 0); n <= 40; ++n) {                                         \
            T got = (T)0x5A, want = (T)0x5A;                                               \
            if (!S && n < 0) { continue; }                                                 \
            if ((i128)(T)n != (i128)n) { break; }  /* n not representable in T */          \
            int st = ev_factorial_##sfx((T)n, &got);                                       \
            int ws = naive_fact_##sfx((T)n, &want);                                        \
            snprintf(k, sizeof k, "fact." #sfx ".%d", n);                                  \
            EV_CHECK(st == ws, "%s: status %d, reference %d", k, st, ws);                  \
            EV_CHECK(st != EV_NUM_OK || got == want, "%s: value differs", k);              \
            if (st == EV_NUM_OK) { FMT(got, v); } else { strcpy(v, "OVERFLOW"); }          \
            EV_OBSERVE(k, "%s", v);                                                        \
        }                                                                                  \
        {                                                                                  \
            T got;                                                                         \
            EV_CHECK(ev_factorial_##sfx(TMAX, &got) == EV_NUM_OVERFLOW, #sfx ": MAX! overflows"); \
        }                                                                                  \
    }

#define FMT_I(x, buf) fmt_i128((i128)(x), (buf))
#define FMT_U(x, buf) fmt_u128((u128)(x), (buf))

EV_IPOW_WIDTH(i8, int8_t, 1, INT8_MIN, INT8_MAX, FMT_I)
EV_IPOW_WIDTH(i16, int16_t, 1, INT16_MIN, INT16_MAX, FMT_I)
EV_IPOW_WIDTH(i32, int32_t, 1, INT32_MIN, INT32_MAX, FMT_I)
EV_IPOW_WIDTH(i64, int64_t, 1, INT64_MIN, INT64_MAX, FMT_I)
EV_IPOW_WIDTH(i128, i128, 1, (-(i128)((~(u128)0) >> 1) - 1), ((i128)((~(u128)0) >> 1)), FMT_I)
EV_IPOW_WIDTH(u8, uint8_t, 0, 0, UINT8_MAX, FMT_U)
EV_IPOW_WIDTH(u16, uint16_t, 0, 0, UINT16_MAX, FMT_U)
EV_IPOW_WIDTH(u32, uint32_t, 0, 0, UINT32_MAX, FMT_U)
EV_IPOW_WIDTH(u64, uint64_t, 0, 0, UINT64_MAX, FMT_U)
EV_IPOW_WIDTH(u128, u128, 0, 0, (~(u128)0), FMT_U)

/* The last n whose factorial fits, per width: n! fits and (n+1)! overflows. */
#define EV_FACT_EDGE(sfx, T, LAST)                                                         \
    {                                                                                      \
        T got;                                                                             \
        EV_CHECK(ev_factorial_##sfx((T)(LAST), &got) == EV_NUM_OK, #sfx ": %d! fits", LAST); \
        EV_CHECK(ev_factorial_##sfx((T)((LAST) + 1), &got) == EV_NUM_OVERFLOW,             \
                 #sfx ": %d! overflows", (LAST) + 1);                                      \
    }

int main(void) {
    sweep_i8();
    sweep_i16();
    sweep_i32();
    sweep_i64();
    sweep_i128();
    sweep_u8();
    sweep_u16();
    sweep_u32();
    sweep_u64();
    sweep_u128();

    EV_FACT_EDGE(i8, int8_t, 5)
    EV_FACT_EDGE(u8, uint8_t, 5)
    EV_FACT_EDGE(i16, int16_t, 7)
    EV_FACT_EDGE(u16, uint16_t, 8)
    EV_FACT_EDGE(i32, int32_t, 12)
    EV_FACT_EDGE(u32, uint32_t, 12)
    EV_FACT_EDGE(i64, int64_t, 20)
    EV_FACT_EDGE(u64, uint64_t, 20)
    EV_FACT_EDGE(i128, i128, 33)
    EV_FACT_EDGE(u128, u128, 34)

    /* Named powers at the edge of each width */
    {
        int32_t r32;
        int64_t r64;
        int8_t r8;
        EV_CHECK(ev_ipow_i32(2, 30, &r32) == EV_NUM_OK && r32 == 1073741824, "2^30 fits int32");
        EV_CHECK(ev_ipow_i32(2, 31, &r32) == EV_NUM_OVERFLOW, "2^31 overflows int32");
        EV_CHECK(ev_ipow_i32(-2, 31, &r32) == EV_NUM_OK && r32 == INT32_MIN, "(-2)^31 is INT32_MIN");
        EV_CHECK(ev_ipow_i64(3, 39, &r64) == EV_NUM_OK && r64 == 4052555153018976267LL, "3^39 fits int64");
        EV_CHECK(ev_ipow_i64(3, 40, &r64) == EV_NUM_OVERFLOW, "3^40 overflows int64");
        EV_CHECK(ev_ipow_i8(-2, 7, &r8) == EV_NUM_OK && r8 == INT8_MIN, "(-2)^7 is INT8_MIN");
        EV_CHECK(ev_ipow_i8(-2, 8, &r8) == EV_NUM_OVERFLOW, "(-2)^8 overflows int8");
        EV_CHECK(ev_ipow_i32(0, 0, &r32) == EV_NUM_OK && r32 == 1, "0^0 is 1");
        EV_CHECK(ev_ipow_i32(7, -3, &r32) == EV_NUM_OK && r32 == 1, "a negative exponent is the empty product");
        u128 ru;
        EV_CHECK(ev_ipow_u128(2, 127, &ru) == EV_NUM_OK && ru == ((u128)1 << 127), "2^127 fits uint128");
        EV_CHECK(ev_ipow_u128(2, 128, &ru) == EV_NUM_OVERFLOW, "2^128 overflows uint128");
    }
    return ev_oracle_finish("ipowOracle");
}
