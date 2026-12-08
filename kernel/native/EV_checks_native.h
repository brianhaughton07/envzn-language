/* EV_checks_native.h — the compiler-injected runtime checks, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * These are written in C so that each has a plain, unmangled symbol the
 * compiler's output can call by name.
 *
 * NOT `EV_ckarith_native.h`, WHICH IS A DIFFERENT THING. That header serves the
 * hand-written C substrate: it reports overflow through a return code so the
 * caller can fail in whatever way its own surface fails. These are the
 * language's checks: they PANIC, because Constitution I.F.ii(a.iii) says an
 * operation that leaves its type's range raises `MathError` and does not wrap.
 * One reports, the other raises; they share the same overflow builtins and
 * nothing else.
 *
 * THE SAME RULE IS ALSO IMPLEMENTED IN `EV_numeric.hpp`, as templates over the
 * result type. Two implementations of one rule can drift, so they are required
 * to agree, message included, and the native test `ehDriver` runs every
 * boundary case through both.
 *
 * WHY ONE FUNCTION PER WIDTH. C has no templates, so the width is in the name.
 * The compiler already knows the result type of every operation, and a name per
 * width lets it call the check with no mangling and no generic machinery.
 *
 * OPERANDS ARRIVE AT THE RESULT WIDTH. The caller casts both operands to the
 * result type before the call, so the check runs at the Envzn result type and
 * not at C's promoted width. At the promoted width `int8 c = a + a` overflows
 * into `int` silently and truncates.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
 * shares one comment: above its `#define`, or one carrying an `Applies to:` line.
 * Here, one comment per operation, each over all ten widths T (i8..i128, u8..u128).
 */
#ifndef EV_CHECKS_NATIVE_H
#define EV_CHECKS_NATIVE_H

#ifdef __cplusplus
#error "EV_checks_native.h is the Envzn check path and is C-only: the C++ backend keeps EV_numeric.hpp (try-panic-recover-design.md §5.8, rule S4)."
#endif

#include <stdint.h>

/* Does:    a + b.
   When:    a checked `+` at the Envzn result width.
   Expects: a, b: already cast to the result width T.
   Returns: the sum.
   Frees:   nothing.
   Fails:   never returns when the result leaves T's range.
   Panics:  MathError "integer addition overflow".
   Applies to: ev_checkadd_<T> */

/* Does:    a - b.
   When:    a checked `-` at the Envzn result width.
   Expects: a, b: already cast to the result width T.
   Returns: the difference.
   Frees:   nothing.
   Fails:   never returns when the result leaves T's range.
   Panics:  MathError "integer subtraction overflow".
   Applies to: ev_checksub_<T> */

/* Does:    a * b.
   When:    a checked `*` at the Envzn result width.
   Expects: a, b: already cast to the result width T.
   Returns: the product.
   Frees:   nothing.
   Fails:   never returns when the result leaves T's range.
   Panics:  MathError "integer multiplication overflow".
   Applies to: ev_checkmul_<T> */

/* Does:    a / b, truncated toward zero.
   When:    a checked `/` on integers.
   Expects: a, b: already cast to the result width T.
   Returns: the quotient.
   Frees:   nothing.
   Fails:   never returns on a zero divisor or MIN / -1.
   Panics:  MathError "division by zero"; signed MIN / -1: "division overflow (...)".
   Applies to: ev_checkdiv_<T> */

/* Does:    a % b; the sign follows `a` (C's remainder).
   When:    a checked `%` on integers.
   Expects: a, b: already cast to the result width T.
   Returns: the remainder.
   Frees:   nothing.
   Fails:   never returns on a zero divisor or MIN % -1.
   Panics:  MathError "modulo by zero"; signed MIN % -1: "modulo overflow (...)".
   Applies to: ev_checkmod_<T> */

/* Does:    a / b, rounded toward negative infinity.
   When:    a checked floor division on integers.
   Expects: a, b: already cast to the result width T.
   Returns: the floored quotient.
   Frees:   nothing.
   Fails:   never returns on a zero divisor or MIN / -1.
   Panics:  MathError "floor division by zero"; MIN / -1: "... result out of range".
   Applies to: ev_floordiv_<T> */

/* Does:    v << n, keeping T's low bits; bits shifted out are dropped.
   When:    a checked `<<`.
   Expects: v: any T. n: 0 to T's width - 1.
   Returns: the shifted value.
   Frees:   nothing.
   Fails:   never returns on a count out of range.
   Panics:  MathError "left-shift count out of range for the operand's width".
   Applies to: ev_shl_<T> */

/* Does:    v >> n; sign-filling for a signed T.
   When:    a checked `>>`.
   Expects: v: any T. n: 0 to T's width - 1.
   Returns: the shifted value.
   Frees:   nothing.
   Fails:   never returns on a count out of range.
   Panics:  MathError "right-shift count out of range for the operand's width".
   Applies to: ev_shr_<T> */

/* Every one of these either returns the exact result or does not return at all.
 * There is no error code and no out-parameter: a checked operation that failed
 * has no value to hand back, and `PANIC` is how the language says so. */
#define EV_DECLARE_CHECKS(SFX, TYPE)                                                               \
    TYPE ev_checkadd_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checksub_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkmul_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkdiv_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkmod_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_floordiv_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_shl_##SFX(TYPE v, int64_t n);                                                          \
    TYPE ev_shr_##SFX(TYPE v, int64_t n);

EV_DECLARE_CHECKS(i8, int8_t)
EV_DECLARE_CHECKS(i16, int16_t)
EV_DECLARE_CHECKS(i32, int32_t)
EV_DECLARE_CHECKS(i64, int64_t)
EV_DECLARE_CHECKS(i128, __int128)
EV_DECLARE_CHECKS(u8, uint8_t)
EV_DECLARE_CHECKS(u16, uint16_t)
EV_DECLARE_CHECKS(u32, uint32_t)
EV_DECLARE_CHECKS(u64, uint64_t)
EV_DECLARE_CHECKS(u128, unsigned __int128)

#undef EV_DECLARE_CHECKS

#endif /* EV_CHECKS_NATIVE_H */
