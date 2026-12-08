/* EV_numeric_native.h — checked integer power and factorial, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The targets of integer `^` and postfix `!`. They are the C equivalents of the
 * templates `ev_ipow<T>` and `ev_factorial<T>` (EV_numeric.hpp). Float `^` needs
 * no function here: it is libm's `pow`.
 *
 * One function per width, for every integer width Envzn has: i8 i16 i32 i64 i128
 * u8 u16 u32 u64 u128. Each returns EV_NUM_OK with the result in `*out`, or
 * EV_NUM_OVERFLOW with `*out` untouched; the caller then raises MathError (the
 * overflow rule, Constitution I.F.ii(a.iii)). The result goes through a pointer
 * so a 128-bit value never needs an ABI return slot.
 *
 * The semantics match the templates statement for statement, so both forms agree
 * on every input: power by squaring, each multiply checked, the square only
 * computed (and checked) when a further exponent bit will use it; an exponent
 * <= 0 yields 1 (the compiler sends negative exponents to float `^`, so a
 * run-time negative is the empty product); factorial of n <= 1 is 1.
 *
 * C99 `inline` (as EV_convert_native.hpp): a C caller that includes this inlines
 * the body, and EV_numeric_native.c supplies the one external definition of each.
 * Inlining matters: an out-of-line call into the library measured 58% slower on
 * integer `^`.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
 * shares one comment: above its `#define`, or one carrying an `Applies to:` line.
 */
#ifndef EV_NUMERIC_NATIVE_H
#define EV_NUMERIC_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EV_NUM_OK       0
#define EV_NUM_OVERFLOW 1

#define EV_NUMERIC_INLINE inline

/* Does:    base ^ exp by squaring, every multiply checked.
   When:    integer `^`; the C twin of the template ev_ipow<T>.
   Expects: base, exp: T; exp <= 0 gives 1.
   Returns: EV_NUM_OK (*out written) or EV_NUM_OVERFLOW.
   Frees:   nothing.
   Fails:   EV_NUM_OVERFLOW; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_ipow_<T> */

/* Does:    n! (factorial), every multiply checked.
   When:    postfix `!`; the C twin of the template ev_factorial<T>.
   Expects: n: T; n <= 1 gives 1.
   Returns: EV_NUM_OK (*out written) or EV_NUM_OVERFLOW.
   Frees:   nothing.
   Fails:   EV_NUM_OVERFLOW; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_factorial_<T> */

#define EV_NUMERIC_DEFS(sfx, T)                                                     \
    EV_NUMERIC_INLINE int ev_ipow_##sfx(T base, T exp, T *out) {                    \
        T result = 1;                                                               \
        while (exp > 0) {                                                           \
            if (exp & 1) {                                                          \
                if (__builtin_mul_overflow(result, base, &result)) {                \
                    return EV_NUM_OVERFLOW;                                         \
                }                                                                   \
            }                                                                       \
            exp >>= 1;                                                              \
            if (exp > 0) {                                                          \
                if (__builtin_mul_overflow(base, base, &base)) {                    \
                    return EV_NUM_OVERFLOW;                                         \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        *out = result;                                                              \
        return EV_NUM_OK;                                                           \
    }                                                                               \
    EV_NUMERIC_INLINE int ev_factorial_##sfx(T n, T *out) {                         \
        T result = 1;                                                               \
        for (T i = 2; i <= n; ++i) {                                                \
            if (__builtin_mul_overflow(result, i, &result)) {                       \
                return EV_NUM_OVERFLOW;                                             \
            }                                                                       \
        }                                                                           \
        *out = result;                                                              \
        return EV_NUM_OK;                                                           \
    }

EV_NUMERIC_DEFS(i8, int8_t)
EV_NUMERIC_DEFS(i16, int16_t)
EV_NUMERIC_DEFS(i32, int32_t)
EV_NUMERIC_DEFS(i64, int64_t)
EV_NUMERIC_DEFS(i128, __int128)
EV_NUMERIC_DEFS(u8, uint8_t)
EV_NUMERIC_DEFS(u16, uint16_t)
EV_NUMERIC_DEFS(u32, uint32_t)
EV_NUMERIC_DEFS(u64, uint64_t)
EV_NUMERIC_DEFS(u128, unsigned __int128)

#ifdef __cplusplus
}
#endif

#endif /* EV_NUMERIC_NATIVE_H */
