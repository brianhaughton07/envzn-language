/* checksOracle.c — the checked-arithmetic floor (EV_checks_native.c) at every width,
 * 128-bit included.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * These are what the LLVM build calls for `+ - * / % ~/ << >>` on integers: each either
 * returns the exact result or raises MathError (ev_panic_math). ehOracle.sh's parity sweep
 * compares the 8- to 64-bit forms with the C++ templates; nothing reached the 128-bit
 * forms (Phase 6's symbol coverage found 16 untested exports). This oracle covers all ten
 * widths, judged by PROPERTIES rather than by a second copy of the code:
 *   add / sub / mul   raise exactly when the mathematical result leaves the type (the
 *                     overflow predicate is written with division, not __builtin_*);
 *   div / mod         raise on zero and on MIN / -1; otherwise q*b + r == a, |r| < |b|,
 *                     and r takes the dividend's sign (C truncation);
 *   ~/  (floordiv)    q*b + r == a with r taking the DIVISOR's sign (flooring, §28.3);
 *   << >>             raise when the count is negative or >= the width; otherwise << is the
 *                     value times 2^n wrapped to the width, and >> floors (arithmetic shift).
 * `ev_panic_math` is replaced here by a C stand-in that longjmps back, so every raising
 * input is checked without a process per case.
 */
#include <setjmp.h>
#include <stdint.h>
#include <string.h>

#include "ev_oracle.h"

static jmp_buf ev_raise_point;
static const char *ev_raised;
_Noreturn void ev_panic_math(const char *what);
_Noreturn void ev_panic_math(const char *what) {
    ev_raised = what;
    longjmp(ev_raise_point, 1);
}

typedef __int128 i128;
typedef unsigned __int128 u128;
#define I128_MAX ((i128)(((u128)1 << 127) - 1))
#define I128_MIN (-I128_MAX - 1)

static uint64_t xs = 0xD1B54A32D192ED03ull;
static uint64_t next(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }
static u128 next128(void) {
    u128 v = ((u128)next() << 64) | next();
    return v >> (next() % 128);   /* every magnitude, not only huge ones */
}

#define RAISES(expr) (setjmp(ev_raise_point) != 0 ? 1 : ((void)(expr), 0))

#define CHECKS_SIGNED(sfx, T, W, TMIN, TMAX)                                                    \
    T ev_checkadd_##sfx(T, T); T ev_checksub_##sfx(T, T); T ev_checkmul_##sfx(T, T);             \
    T ev_checkdiv_##sfx(T, T); T ev_checkmod_##sfx(T, T); T ev_floordiv_##sfx(T, T);             \
    T ev_shl_##sfx(T, int64_t); T ev_shr_##sfx(T, int64_t);                                      \
    static long one_##sfx(T a, T b, int64_t n) {                                                 \
        long bad = 0;                                                                            \
        volatile T r;                                                                            \
        int add_ovf = (b > 0 && a > TMAX - b) || (b < 0 && a < TMIN - b);                        \
        int sub_ovf = (b < 0 && a > TMAX + b) || (b > 0 && a < TMIN + b);                        \
        int mul_ovf;                                                                             \
        if (a == 0 || b == 0) mul_ovf = 0;                                                       \
        else if (a > 0) mul_ovf = b > 0 ? a > TMAX / b : b < TMIN / a;                           \
        else mul_ovf = b > 0 ? a < TMIN / b : b < TMAX / a;                                      \
        if (RAISES(r = ev_checkadd_##sfx(a, b)) != add_ovf) bad++;                               \
        else if (!add_ovf && r - b != a) bad++;                                                  \
        if (RAISES(r = ev_checksub_##sfx(a, b)) != sub_ovf) bad++;                               \
        else if (!sub_ovf && r + b != a) bad++;                                                  \
        if (RAISES(r = ev_checkmul_##sfx(a, b)) != mul_ovf) bad++;                               \
        else if (!mul_ovf && a != 0 && (r / a != b || r % a != 0)) bad++;                        \
        int div_bad = b == 0 || (a == TMIN && b == -1);                                          \
        if (RAISES(r = ev_checkdiv_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad) {                                                                     \
            T q = r, m = (T)((u128)a - (u128)q * (u128)b);  /* wrapping: defined, and exact */   \
            if (!(m == 0 || (m < 0) == (a < 0)) || (m < 0 ? -m : m) >= (b < 0 ? -(u128)b : (u128)b)) bad++; \
        }                                                                                        \
        if (RAISES(r = ev_checkmod_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad && !(r == 0 || (r < 0) == (a < 0))) bad++;                             \
        if (RAISES(r = ev_floordiv_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad) {                                                                     \
            T q = r, m = (T)((u128)a - (u128)q * (u128)b);                                       \
            if (!(m == 0 || (m < 0) == (b < 0))) bad++;                                          \
        }                                                                                        \
        int sh_bad = n < 0 || n >= (W);                                                          \
        if (RAISES(r = ev_shl_##sfx(a, n)) != sh_bad) bad++;                                     \
        else if (!sh_bad && r != (T)((u128)a << n)) bad++;                                       \
        if (RAISES(r = ev_shr_##sfx(a, n)) != sh_bad) bad++;                                     \
        else if (!sh_bad) {                                                                      \
            /* floor(a / 2^n): an arithmetic shift */                                            \
            i128 p = (i128)1 << (n > 126 ? 126 : n);                                             \
            i128 want = n > 126 ? (a < 0 ? -1 : 0) : (i128)a / p - (((i128)a % p != 0) && a < 0); \
            if ((i128)r != want) bad++;                                                          \
        }                                                                                        \
        return bad;                                                                              \
    }                                                                                            \
    static void sweep_##sfx(void) {                                                              \
        const T edge[] = {0, 1, (T)-1, 2, (T)-2, 3, 7, (T)-7, TMAX, TMIN, (T)(TMAX - 1),         \
                          (T)(TMIN + 1), (T)(TMAX / 2), (T)(TMIN / 2), (T)(TMAX / 2 + 1)};        \
        const int64_t shifts[] = {-1, 0, 1, (W) / 2, (W) - 1, (W), (W) + 1, INT64_MIN, INT64_MAX}; \
        long bad = 0, cases = 0;                                                                 \
        for (size_t i = 0; i < sizeof edge / sizeof edge[0]; ++i)                                \
            for (size_t j = 0; j < sizeof edge / sizeof edge[0]; ++j)                            \
                for (size_t k = 0; k < sizeof shifts / sizeof shifts[0]; ++k, ++cases)           \
                    bad += one_##sfx(edge[i], edge[j], shifts[k]);                               \
        for (int t = 0; t < 20000; ++t, ++cases) {                                               \
            T a = (T)next128(), b = (T)next128();                                                \
            if (next() & 1) a = (T)(0 - (u128)a);   /* not -a: -MIN is overflow */                \
            if (next() & 1) b = (T)(0 - (u128)b);                                                \
            bad += one_##sfx(a, b, (int64_t)(next() % ((W) + 4)) - 2);                           \
        }                                                                                        \
        EV_CHECK(bad == 0, #sfx ": %ld wrong answers in %ld cases", bad, cases);                 \
    }

#define CHECKS_UNSIGNED(sfx, T, W, TMAX)                                                        \
    T ev_checkadd_##sfx(T, T); T ev_checksub_##sfx(T, T); T ev_checkmul_##sfx(T, T);             \
    T ev_checkdiv_##sfx(T, T); T ev_checkmod_##sfx(T, T); T ev_floordiv_##sfx(T, T);             \
    T ev_shl_##sfx(T, int64_t); T ev_shr_##sfx(T, int64_t);                                      \
    static long one_##sfx(T a, T b, int64_t n) {                                                 \
        long bad = 0;                                                                            \
        volatile T r;                                                                            \
        int add_ovf = a > TMAX - b, sub_ovf = a < b, mul_ovf = b != 0 && a > TMAX / b;           \
        if (RAISES(r = ev_checkadd_##sfx(a, b)) != add_ovf) bad++;                               \
        else if (!add_ovf && (T)(r - b) != a) bad++;                                             \
        if (RAISES(r = ev_checksub_##sfx(a, b)) != sub_ovf) bad++;                               \
        else if (!sub_ovf && (T)(r + b) != a) bad++;                                             \
        if (RAISES(r = ev_checkmul_##sfx(a, b)) != mul_ovf) bad++;                               \
        else if (!mul_ovf && a != 0 && (r / a != b || r % a != 0)) bad++;                        \
        int div_bad = b == 0;                                                                    \
        if (RAISES(r = ev_checkdiv_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad && (a - r * b >= b)) bad++;                                            \
        if (RAISES(r = ev_checkmod_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad && (r >= b || (a - r) % b != 0)) bad++;                                \
        if (RAISES(r = ev_floordiv_##sfx(a, b)) != div_bad) bad++;                               \
        else if (!div_bad && (a - r * b >= b)) bad++;                                            \
        int sh_bad = n < 0 || n >= (W);                                                          \
        if (RAISES(r = ev_shl_##sfx(a, n)) != sh_bad) bad++;                                     \
        else if (!sh_bad && r != (T)((u128)a << n)) bad++;                                       \
        if (RAISES(r = ev_shr_##sfx(a, n)) != sh_bad) bad++;                                     \
        else if (!sh_bad && r != (T)((u128)a >> n)) bad++;                                       \
        return bad;                                                                              \
    }                                                                                            \
    static void sweep_##sfx(void) {                                                              \
        const T edge[] = {0, 1, 2, 3, 7, TMAX, (T)(TMAX - 1), (T)(TMAX / 2), (T)(TMAX / 2 + 1)}; \
        const int64_t shifts[] = {-1, 0, 1, (W) / 2, (W) - 1, (W), (W) + 1, INT64_MIN, INT64_MAX}; \
        long bad = 0, cases = 0;                                                                 \
        for (size_t i = 0; i < sizeof edge / sizeof edge[0]; ++i)                                \
            for (size_t j = 0; j < sizeof edge / sizeof edge[0]; ++j)                            \
                for (size_t k = 0; k < sizeof shifts / sizeof shifts[0]; ++k, ++cases)           \
                    bad += one_##sfx(edge[i], edge[j], shifts[k]);                               \
        for (int t = 0; t < 20000; ++t, ++cases)                                                 \
            bad += one_##sfx((T)next128(), (T)next128(), (int64_t)(next() % ((W) + 4)) - 2);     \
        EV_CHECK(bad == 0, #sfx ": %ld wrong answers in %ld cases", bad, cases);                 \
    }

CHECKS_SIGNED(i8, int8_t, 8, INT8_MIN, INT8_MAX)
CHECKS_SIGNED(i16, int16_t, 16, INT16_MIN, INT16_MAX)
CHECKS_SIGNED(i32, int32_t, 32, INT32_MIN, INT32_MAX)
CHECKS_SIGNED(i64, int64_t, 64, INT64_MIN, INT64_MAX)
CHECKS_SIGNED(i128, i128, 128, I128_MIN, I128_MAX)
CHECKS_UNSIGNED(u8, uint8_t, 8, UINT8_MAX)
CHECKS_UNSIGNED(u16, uint16_t, 16, UINT16_MAX)
CHECKS_UNSIGNED(u32, uint32_t, 32, UINT32_MAX)
CHECKS_UNSIGNED(u64, uint64_t, 64, UINT64_MAX)
CHECKS_UNSIGNED(u128, u128, 128, ((u128)0 - 1))

int main(void) {
    sweep_i8(); sweep_i16(); sweep_i32(); sweep_i64(); sweep_i128();
    sweep_u8(); sweep_u16(); sweep_u32(); sweep_u64(); sweep_u128();
    /* the messages a developer reads */
    EV_CHECK(RAISES(ev_checkdiv_i128(I128_MIN, -1)) && strstr(ev_raised, "minimum value divided by -1"),
             "int128 MIN / -1 names the overflow");
    EV_CHECK(RAISES(ev_checkadd_u128((u128)0 - 1, 1)) && strstr(ev_raised, "addition overflow"),
             "uint128 MAX + 1 names the addition");
    EV_CHECK(RAISES(ev_shl_i128(1, 128)) && strstr(ev_raised, "left-shift count"), "int128 << 128 names the shift");
    EV_CHECK(ev_floordiv_i128(-7, 2) == -4 && ev_checkdiv_i128(-7, 2) == -3, "int128: -7 ~/ 2 is -4, -7 / 2 is -3");
    EV_CHECK(ev_shl_i64(-1, 1) == -2 && ev_shl_i8(-128, 1) == 0, "<< of a negative value is the wrapped product");
    return ev_oracle_finish("checksOracle");
}
