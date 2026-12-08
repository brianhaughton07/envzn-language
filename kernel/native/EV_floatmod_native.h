// EV_floatmod_native.h — header-inline C intrinsic for `%` on floating-point operands.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Envzn defines `%` on integers and on floats (Constitution I.F.ii(a)), but C has no `%` on
// floating-point operands: `a % b` on two doubles does not compile. This is the libm binding
// that gives `%` its float form.
//
// Written as C, header-inline (`static inline`, no `.c`/`.o`) — the same shape as
// EV_wraparith_native.h rather than the out-of-line EV_*_native.c shims. `fmod` is a libm call
// either way; keeping the wrapper inline means the call site is a direct `fmod`/`fmodf` with no
// second frame, and lets the compiler use an `frem`-style intrinsic where the target has one.
//
// SEMANTICS — C's `fmod`, which is exactly the integer `%` extended to reals: the result has the
// SIGN OF THE DIVIDEND and satisfies `a == trunc(a/b)*b + fmod(a,b)` exactly, with no rounding
// error introduced by the operation itself. That last property is why this is a libm binding and
// not `a - b * Math->trunc(a / b)` written in Envzn: the subtraction form loses precision once
// `a` is large relative to `b`, while `fmod` is exact by construction.
//
// Division by zero yields NaN and not a PANIC, which is the float contract of Constitution
// I.F.ii(a.iii): floating-point types are untrapped and follow IEEE 754 exactly. The integer `%`
// keeps its MathError PANIC on a zero divisor (`_ev_checkmod`); the two divisor-zero behaviours
// differ because the two types' overflow rules differ, exactly as for `/`.
//
// The compiler emits a call to one of these for a float-typed `%`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#ifndef EV_FLOATMOD_NATIVE_H
#define EV_FLOATMOD_NATIVE_H
#include <math.h>

// Does:    a % b on float64: C's fmod, the sign of `a`, exact.
// When:    a float64 `%`; the compiler writes this call.
// Expects: a, b: any float64.
// Returns: the remainder; NaN for b == 0 (IEEE, untrapped).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline double ev_fmod_f64(double a, double b) { return fmod(a, b); }

// `fmodf` rather than a promotion through `fmod`, so the precision is the operand type's own.
//
// Does:    a % b on float32: fmodf, at float32's own precision.
// When:    a float32 `%`; the compiler writes this call.
// Expects: a, b: any float32.
// Returns: the remainder; NaN for b == 0 (IEEE, untrapped).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline float ev_fmod_f32(float a, float b) { return fmodf(a, b); }

#endif  // EV_FLOATMOD_NATIVE_H
