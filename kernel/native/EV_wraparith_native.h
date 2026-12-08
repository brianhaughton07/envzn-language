// EV_wraparith_native.h — header-inline C intrinsics for the wrapping operators &+ &- &*.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The only sanctioned modular integer arithmetic in Envzn: the explicit, searchable escape from
// the overflow-PANIC default (Constitution I.F.ii(a.iv): a bare + - * on a fixed-width integer
// PANICs on overflow; `a &* b` wraps mod 2^N instead). Written as C, header-inline (`static
// inline`, no `.c`/`.o`), unlike the out-of-line EV_*_native.c shims, because each is a single
// machine instruction: a called wrap-multiply in String.hash (four per code point) would defeat
// inlining and vectorization. At -O3 each collapses to exactly one `mul`/`add`/`imul`, the same
// machine code as a bare `*`/`+`.
//
// The wrap is expressed as `(T)(UT)((UT)a OP (UT)b)`: the operation runs in the unsigned
// same-width type UT, which is modular by definition (a UT narrower than `int` promotes to `int`,
// and the `(UT)` cast truncates it back mod 2^N); the outer `(T)` reinterprets to the result type
// as two's complement. Signed `*` overflow is undefined in C, so the unsigned detour is what
// makes the wrap well-defined.
//
// The compiler emits a call to one of these for `&+`, `&-` and `&*`, chosen by the result width.
// Every integer width has one.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#ifndef EV_WRAPARITH_NATIVE_H
#define EV_WRAPARITH_NATIVE_H
#include <stdint.h>

// The `* 1u` in ev_wrapmul is load-bearing. C promotes a uint16_t operand to signed int before
// multiplying, so `(UT)a * (UT)b` for 16-bit widths is an int multiply: 47350 * 52875 overflows
// int, which is undefined behaviour, in the one operator whose contract is to wrap. Multiplying
// by 1u first promotes to unsigned int instead (unsigned arithmetic wraps, by definition); at
// 32 bits and up it converts to UT itself and changes nothing. Add and subtract cannot overflow
// int at 8 or 16 bits, so they need no such step. The native test inlineArithOracle covers it.
//
// Does:    a + b, a - b or a * b (by name), wrapping modulo 2^N.
// When:    the wrapping operators `&+ &- &*`; the compiler writes these calls.
// Expects: a, b: any values of T.
// Returns: the wrapped result.
// Frees:   nothing.
// Fails:   never: wrapping is the contract.
// Panics:  never.
// Applies to: ev_wrapadd_<T>, ev_wrapsub_<T>, ev_wrapmul_<T>
#define EV_WRAP_OPS(T, UT, sfx) \
    static inline T ev_wrapadd_##sfx(T a, T b) { return (T)(UT)((UT)a + (UT)b); } \
    static inline T ev_wrapsub_##sfx(T a, T b) { return (T)(UT)((UT)a - (UT)b); } \
    static inline T ev_wrapmul_##sfx(T a, T b) { return (T)(UT)((UT)a * 1u * (UT)b); }

EV_WRAP_OPS(int8_t,            uint8_t,            i8)
EV_WRAP_OPS(uint8_t,           uint8_t,            u8)
EV_WRAP_OPS(int16_t,           uint16_t,           i16)
EV_WRAP_OPS(uint16_t,          uint16_t,           u16)
EV_WRAP_OPS(int32_t,           uint32_t,           i32)
EV_WRAP_OPS(uint32_t,          uint32_t,           u32)
EV_WRAP_OPS(int64_t,           uint64_t,           i64)
EV_WRAP_OPS(uint64_t,          uint64_t,           u64)
EV_WRAP_OPS(__int128,          unsigned __int128,  i128)
EV_WRAP_OPS(unsigned __int128, unsigned __int128,  u128)

#undef EV_WRAP_OPS
#endif  // EV_WRAPARITH_NATIVE_H
