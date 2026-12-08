/* EV_checks_native.c — the compiler-injected runtime checks, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The header is the source of truth for the surface and holds every contract;
 * this file is the behaviour. Every guard below mirrors one in `EV_numeric.hpp`,
 * message included. The native test compares the text, because "both raised" is
 * not agreement when one says "division by zero" and the other "modulo by zero".
 *
 * ┌─ THE GUARDS, ONE LINE EACH ────────────────────────────────────────────┐
 * │ ev_checkadd_*   __builtin_add_overflow       "integer addition overflow"│
 * │ ev_checksub_*   __builtin_sub_overflow       "integer subtraction ..."  │
 * │ ev_checkmul_*   __builtin_mul_overflow       "integer multiplication ..."│
 * │ ev_checkdiv_*   b == 0                       "division by zero"         │
 * │                 signed: a == MIN && b == -1  "division overflow (...)"  │
 * │ ev_checkmod_*   b == 0                       "modulo by zero"           │
 * │                 signed: a == MIN && b == -1  "modulo overflow (...)"    │
 * │ ev_floordiv_*   b == 0                       "floor division by zero"   │
 * │                 signed: a == MIN && b == -1  "floor division result ..."│
 * │ ev_shl_*        n < 0 || n >= width          "left-shift count out ..." │
 * │ ev_shr_*        n < 0 || n >= width          "right-shift count out ..."│
 * └────────────────────────────────────────────────────────────────────────┘
 *
 * The unsigned forms carry exactly two fewer guards, and their absence is a
 * fact about the type, not an omission: there is no minimum to divide by -1, and
 * `(TYPE)-1` is the maximum, not a negative. Writing the guard anyway would be
 * dead code that reads like a live check.
 *
 * WHY THE DEFINITIONS ARE MACRO-EXPANDED. Ten widths times eight operations is
 * eighty functions, and a hand-written eighty is eighty chances for one width to
 * differ from its neighbours in a way no reader would see. One definition per
 * operation, expanded per width, makes a difference between widths impossible to
 * write by accident.
 */
#include "EV_checks_native.h"

#include "EV_personality.h"

/* ── the signed forms ──────────────────────────────────────────────────────
 *
 * `MINV` is the type's minimum, passed in because `__int128` has no limits
 * macro and because computing it inside would repeat the width in two places.
 */
#define EV_CHECKS_SIGNED(SFX, TYPE, WIDTH, MINV)                                                   \
    TYPE ev_checkadd_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_add_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer addition overflow");                                            \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checksub_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_sub_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer subtraction overflow");                                         \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checkmul_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_mul_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer multiplication overflow");                                      \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checkdiv_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("division by zero");                                                     \
        }                                                                                          \
        if (b == (TYPE)-1 && a == (MINV)) {                                                        \
            ev_panic_math("division overflow (minimum value divided by -1)");                      \
        }                                                                                          \
        return a / b;                                                                              \
    }                                                                                              \
    TYPE ev_checkmod_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("modulo by zero");                                                       \
        }                                                                                          \
        if (b == (TYPE)-1 && a == (MINV)) {                                                        \
            ev_panic_math("modulo overflow (minimum value modulo -1)");                            \
        }                                                                                          \
        return a % b;                                                                              \
    }                                                                                              \
    TYPE ev_floordiv_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("floor division by zero");                                               \
        }                                                                                          \
        if (b == (TYPE)-1 && a == (MINV)) {                                                        \
            ev_panic_math("floor division result out of range");                                   \
        }                                                                                          \
        TYPE q = a / b;                                                                            \
        TYPE rem = a % b;                                                                          \
        /* C truncates toward zero; Envzn floors toward negative infinity, so a  */                \
        /* non-zero remainder with operands of opposite sign is one step short.  */                \
        if (rem != 0 && ((a < 0) != (b < 0))) {                                                    \
            q -= 1;                                                                                \
        }                                                                                          \
        return q;                                                                                  \
    }                                                                                              \
    EV_CHECKS_SHIFTS(SFX, TYPE, WIDTH)

/* ── the unsigned forms ────────────────────────────────────────────────────*/
#define EV_CHECKS_UNSIGNED(SFX, TYPE, WIDTH)                                                       \
    TYPE ev_checkadd_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_add_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer addition overflow");                                            \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checksub_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_sub_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer subtraction overflow");                                         \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checkmul_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        TYPE r;                                                                                    \
        if (__builtin_mul_overflow(a, b, &r)) {                                                    \
            ev_panic_math("integer multiplication overflow");                                      \
        }                                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    TYPE ev_checkdiv_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("division by zero");                                                     \
        }                                                                                          \
        return a / b;                                                                              \
    }                                                                                              \
    TYPE ev_checkmod_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("modulo by zero");                                                       \
        }                                                                                          \
        return a % b;                                                                              \
    }                                                                                              \
    TYPE ev_floordiv_##SFX(TYPE a, TYPE b)                                                         \
    {                                                                                              \
        if (b == 0) {                                                                              \
            ev_panic_math("floor division by zero");                                               \
        }                                                                                          \
        /* Unsigned operands cannot differ in sign, so truncation is flooring.  */                 \
        return a / b;                                                                              \
    }                                                                                              \
    EV_CHECKS_SHIFTS(SFX, TYPE, WIDTH)

/* ── the shifts, identical either way ──────────────────────────────────────
 *
 * The count is policed, never the value: shifting significant bits off the end
 * is legitimate (Constitution I.F.ii(c.iv)). `n` arrives as int64 because the
 * count's own type is whatever the source wrote, and a negative one has to be
 * detectable, not wrapped into a huge unsigned. Without the check, C would run
 * `int8 x LSHIFT 10` as a 32-bit shift and truncate it back to 0.
 */
#define EV_CHECKS_SHIFTS(SFX, TYPE, WIDTH)                                                         \
    TYPE ev_shl_##SFX(TYPE v, int64_t n)                                                           \
    {                                                                                              \
        if (n < 0 || (uint64_t)n >= (WIDTH)) {                                                     \
            ev_panic_math("left-shift count out of range for the operand's width");                \
        }                                                                                          \
        /* Through unsigned __int128, not `v << n`: in C, shifting a negative signed value  */  \
        /* left is undefined, and so is shifting a 1 into the sign bit, and `int8 -1 << 1`  */  \
        /* is ordinary Envzn. The native test checksOracle covers it.                       */  \
        /* The unsigned shift is defined, n < 128 here, and the narrowing back to TYPE      */  \
        /* keeps the low WIDTH bits: the same two's-complement result, every step defined. */  \
        return (TYPE)((unsigned __int128)v << n);                                                  \
    }                                                                                              \
    TYPE ev_shr_##SFX(TYPE v, int64_t n)                                                           \
    {                                                                                              \
        if (n < 0 || (uint64_t)n >= (WIDTH)) {                                                     \
            ev_panic_math("right-shift count out of range for the operand's width");               \
        }                                                                                          \
        return (TYPE)(v >> n);                                                                     \
    }

EV_CHECKS_SIGNED(i8, int8_t, 8, INT8_MIN)
EV_CHECKS_SIGNED(i16, int16_t, 16, INT16_MIN)
EV_CHECKS_SIGNED(i32, int32_t, 32, INT32_MIN)
EV_CHECKS_SIGNED(i64, int64_t, 64, INT64_MIN)
/* INT128_MIN spelled without `(__int128)1 << 127`, which shifts a 1 into the sign bit — undefined in C. */
EV_CHECKS_SIGNED(i128, __int128, 128, (-(__int128)(((unsigned __int128)1 << 127) - 1) - 1))

EV_CHECKS_UNSIGNED(u8, uint8_t, 8)
EV_CHECKS_UNSIGNED(u16, uint16_t, 16)
EV_CHECKS_UNSIGNED(u32, uint32_t, 32)
EV_CHECKS_UNSIGNED(u64, uint64_t, 64)
EV_CHECKS_UNSIGNED(u128, unsigned __int128, 128)

#undef EV_CHECKS_SIGNED
#undef EV_CHECKS_UNSIGNED
#undef EV_CHECKS_SHIFTS

/* ── the four math panics that take no argument ─────────────────────────────
 *
 * Each covers several of the messages above with one normalized text, for a
 * caller that does its own check inline and only needs somewhere to raise. The
 * error type is MathError, as above. */

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_overflow(void) { ev_panic_math("integer arithmetic overflow"); }

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_divide_by_zero(void) { ev_panic_math("division by zero"); }

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_divide_overflow(void)
{
    ev_panic_math("division overflow (minimum value divided by -1)");
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_shift_count(void)
{
    ev_panic_math("shift count out of range for the operand's width");
}
