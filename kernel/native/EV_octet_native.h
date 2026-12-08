/* EV_octet_native.h — checked `binary` (octet) arithmetic, in C, returning a status.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The same checks as EV_octetarith_native.h's `ENVZN::ev_check_binary_*`, for a caller that
 * cannot use those: they raise through `_ev_math_throw`, and these return a status instead.
 * For every integer partner width (i8 .. u128):
 *
 *   ev_octet_add_<w> (uint8_t octet, T n, uint8_t *out)   octet + n
 *   ev_octet_sub_<w> (uint8_t octet, T n, uint8_t *out)   octet - n
 *   ev_octet_rsub_<w>(T n, uint8_t octet, uint8_t *out)   n - octet
 *   ev_octet_from_<w>(T v, uint8_t *out)                  the bare narrow: v must be 0x00..0xFF
 *
 * Each returns EV_OCTET_OK with the result in `*out`, or the error as a status, with `*out`
 * untouched: EV_OCTET_OVERFLOW where the raising form says "octet addition overflows 0xFF",
 * EV_OCTET_UNDERFLOW where it says "octet subtraction underflows 0x00". The two forms agree
 * branch for branch. The status follows the bound the exact result crossed, so `octet + n`
 * for a negative n is an underflow. The native tests inlineArithOracle and octetOracle hold
 * the two forms to the same answer on every input they try. The caller raises MathError with
 * the matching message.
 *
 * C99 `inline`, as EV_numeric_native.h: EV_octet_native.c supplies the external definitions.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
 * shares one comment: above its `#define`, or one carrying an `Applies to:` line.
 */
#ifndef EV_OCTET_NATIVE_H
#define EV_OCTET_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EV_OCTET_OK        0
#define EV_OCTET_OVERFLOW  1   /* "octet addition overflows 0xFF" */
#define EV_OCTET_UNDERFLOW 2   /* "octet subtraction underflows 0x00" */

#define EV_OCTET_INLINE inline

/* Does:    octet + n, checked into 0x00..0xFF.
   When:    `binary +/- integer`, and the narrow to `binary`; the status twin of ev_check_binary_*.
   Expects: octet: the byte. n: any partner T. out: the result.
   Returns: EV_OCTET_OK (*out written), EV_OCTET_OVERFLOW or EV_OCTET_UNDERFLOW.
   Frees:   nothing.
   Fails:   a non-OK status; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_octet_add_<T> */

/* Does:    octet - n, checked into 0x00..0xFF.
   When:    `binary +/- integer`, and the narrow to `binary`; the status twin of ev_check_binary_*.
   Expects: octet: the byte. n: any partner T. out: the result.
   Returns: EV_OCTET_OK (*out written), EV_OCTET_OVERFLOW or EV_OCTET_UNDERFLOW.
   Frees:   nothing.
   Fails:   a non-OK status; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_octet_sub_<T> */

/* Does:    n - octet, checked into 0x00..0xFF (source order).
   When:    `binary +/- integer`, and the narrow to `binary`; the status twin of ev_check_binary_*.
   Expects: n: any partner T. octet: the byte. out: the result.
   Returns: EV_OCTET_OK (*out written), EV_OCTET_OVERFLOW or EV_OCTET_UNDERFLOW.
   Frees:   nothing.
   Fails:   a non-OK status; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_octet_rsub_<T> */

/* Does:    narrows `v` to a byte, which it must already fit.
   When:    `binary +/- integer`, and the narrow to `binary`; the status twin of ev_check_binary_*.
   Expects: v: any T. out: the byte.
   Returns: EV_OCTET_OK (*out written), EV_OCTET_OVERFLOW or EV_OCTET_UNDERFLOW.
   Frees:   nothing.
   Fails:   a non-OK status; `*out` untouched. The caller raises MathError.
   Panics:  never.
   Applies to: ev_octet_from_<T> */

/* The narrow after an exact sum: which bound it crossed decides the status. Each
   of the two macros ends the function it is used in. */
#define EV_OCTET_NARROW_S(r, out)                                                    \
    do {                                                                             \
        if ((r) > 255) return EV_OCTET_OVERFLOW;                                     \
        if ((r) < 0) return EV_OCTET_UNDERFLOW;                                      \
        *(out) = (uint8_t)(r);                                                       \
        return EV_OCTET_OK;                                                          \
    } while (0)
#define EV_OCTET_NARROW_U(r, out)                                                    \
    do {                                                                             \
        if ((r) > 255) return EV_OCTET_OVERFLOW;                                     \
        *(out) = (uint8_t)(r);                                                       \
        return EV_OCTET_OK;                                                          \
    } while (0)

#define EV_OCTET_DEFS_S(sfx, T)                                                                   \
    EV_OCTET_INLINE int ev_octet_add_##sfx(uint8_t octet, T n, uint8_t *out) {                    \
        __int128 r;                                                                               \
        if (__builtin_add_overflow((__int128)octet, (__int128)n, &r)) return EV_OCTET_OVERFLOW;   \
        EV_OCTET_NARROW_S(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_sub_##sfx(uint8_t octet, T n, uint8_t *out) {                    \
        __int128 r;                                                                               \
        if (__builtin_sub_overflow((__int128)octet, (__int128)n, &r)) return EV_OCTET_UNDERFLOW;  \
        EV_OCTET_NARROW_S(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_rsub_##sfx(T n, uint8_t octet, uint8_t *out) {                   \
        __int128 r;                                                                               \
        if (__builtin_sub_overflow((__int128)n, (__int128)octet, &r)) return EV_OCTET_UNDERFLOW;  \
        EV_OCTET_NARROW_S(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_from_##sfx(T v, uint8_t *out) {                                  \
        __int128 r = (__int128)v;                                                                 \
        EV_OCTET_NARROW_S(r, out);                                                                \
    }

#define EV_OCTET_DEFS_U(sfx, T)                                                                   \
    EV_OCTET_INLINE int ev_octet_add_##sfx(uint8_t octet, T n, uint8_t *out) {                    \
        unsigned __int128 r;                                                                      \
        if (__builtin_add_overflow((unsigned __int128)octet, (unsigned __int128)n, &r))           \
            return EV_OCTET_OVERFLOW;                                                             \
        EV_OCTET_NARROW_U(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_sub_##sfx(uint8_t octet, T n, uint8_t *out) {                    \
        unsigned __int128 r;                                                                      \
        if (__builtin_sub_overflow((unsigned __int128)octet, (unsigned __int128)n, &r))           \
            return EV_OCTET_UNDERFLOW;                                                            \
        EV_OCTET_NARROW_U(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_rsub_##sfx(T n, uint8_t octet, uint8_t *out) {                   \
        unsigned __int128 r;                                                                      \
        if (__builtin_sub_overflow((unsigned __int128)n, (unsigned __int128)octet, &r))           \
            return EV_OCTET_UNDERFLOW;                                                            \
        EV_OCTET_NARROW_U(r, out);                                                                \
    }                                                                                             \
    EV_OCTET_INLINE int ev_octet_from_##sfx(T v, uint8_t *out) {                                  \
        unsigned __int128 r = (unsigned __int128)v;                                               \
        EV_OCTET_NARROW_U(r, out);                                                                \
    }

EV_OCTET_DEFS_S(i8, int8_t)
EV_OCTET_DEFS_U(u8, uint8_t)
EV_OCTET_DEFS_S(i16, int16_t)
EV_OCTET_DEFS_U(u16, uint16_t)
EV_OCTET_DEFS_S(i32, int32_t)
EV_OCTET_DEFS_U(u32, uint32_t)
EV_OCTET_DEFS_S(i64, int64_t)
EV_OCTET_DEFS_U(u64, uint64_t)
EV_OCTET_DEFS_S(i128, __int128)
EV_OCTET_DEFS_U(u128, unsigned __int128)

#ifdef __cplusplus
}
#endif

#endif /* EV_OCTET_NATIVE_H */
