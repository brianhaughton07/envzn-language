// EV_binary.hpp — the `binary` octet primitive (Constitution I.D.i(b.i)).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// `binary` is Envzn's 8-bit opaque octet: a bit pattern, not a number. It is
// deliberately not in GROUP Numeric, and the language admits only assignment,
// offsets, the keyword-bitwise operators and comparison on it.
//
// A one-field struct is what makes that hold here, and the shape is chosen to
// match the language rule exactly.
//
// The rule is asymmetric: an octet widens out to a number implicitly (every
// ByteBuffer read, every hash, every codec depends on `uint32 w = buf[i]`), but
// a number never becomes an octet without being asked. So the struct has an
// implicit conversion out and an explicit constructor in, and the type carries
// the rule so that code using it does not have to restate it at every site.
//
// Layout is unaffected: size 1, alignment 1, trivially copyable, standard
// layout, unique object representation. So an array of `binary` is
// bit-identical to an array of `uint8_t`, `memcpy` round-trips, and the pointer
// reinterprets freely at the C boundary (POSIX read/write and EV_buf both take
// `void*`).
//
// The standard library's `std::byte` solves the same problem the same way. This
// is a separate type so that `binary`'s definition does not depend on that
// library: it is a plain 8-bit value with these semantics and nothing else.
//
// Assignment and widening need no code: the conversion operator gives them.
// What is written out is comparison (see below) and the bit family, because
// those must return an octet and not a promoted int.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#include <compare>
#include <type_traits>

struct binary {
    uint8_t v;
    constexpr binary() noexcept : v(0) {}                    // an octet defaults to zero (Constitution I.D.i(b))

    // In: explicit, and it has to be. With an implicit conversion in both
    // directions almost every mixed expression is ambiguous: `b & 0x0F` can
    // convert the octet out or the literal in, `b == b` likewise, and neither
    // candidate is better. Declaring or withdrawing comparison operators does
    // not escape that; it only moves which operator reports it.
    //
    // Does:    makes an octet from a byte value.
    // When:    a number explicitly becoming an octet.
    // Expects: x: the byte.
    // Returns: the octet.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    constexpr explicit binary(uint8_t x) noexcept : v(x) {}

    // Comparison is declared, not left to the conversion. With only the
    // outbound conversion, `a == b` is ambiguous: the rewritten and reversed
    // candidates each convert one side and neither is better. These are exact
    // on both operands, so they win outright, and being defaulted they compare
    // the single byte, which is what comparing octets means.
    // `<=>` supplies `<`, `>`, `<=`, `>=`; `==` supplies `!=`.
    //
    // Does:    compares two octets by their byte value.
    // When:    any of the six comparisons between two octets.
    // Expects: two octets.
    // Returns: the comparison's result.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    // Applies to: operator==, operator<=>
    friend constexpr bool operator==(binary, binary) noexcept = default;
    friend constexpr auto operator<=>(binary, binary) noexcept = default;

    // Out: total and implicit.
    //
    // Does:    the octet's byte value.
    // When:    an octet used where a number is expected.
    // Expects: nothing.
    // Returns: the byte.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    constexpr operator uint8_t() const noexcept { return v; }
};

// ── the keyword-bitwise family ───────────────────────────────────────────────
// Written out because the operands convert to `uint8_t` and the built-in
// operators would promote the result to `int`; these keep it an octet. The
// exact (binary, binary) match also outranks the conversion path, so these win
// overload resolution. BAND / BOR / BXOR / BNOT take octets; a shift count is
// a quantity, so the shifts are asymmetric by design: you shift by an amount,
// not by a bit pattern.
//
// Does:    the bitwise AND, OR, XOR or NOT of octets.
// When:    BAND, BOR, BXOR and BNOT on `binary` operands.
// Expects: octets.
// Returns: an octet.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// Applies to: operator&, operator|, operator^, operator~
constexpr binary operator&(binary a, binary b) noexcept { return binary(a.v & b.v); }
constexpr binary operator|(binary a, binary b) noexcept { return binary(a.v | b.v); }
constexpr binary operator^(binary a, binary b) noexcept { return binary(a.v ^ b.v); }
constexpr binary operator~(binary a) noexcept {
    return binary(static_cast<uint8_t>(~static_cast<unsigned>(a.v) & 0xFFu));
}

// A shift of eight or more positions clears an 8-bit value, so that is what
// these return: total, defined, and the answer a reader expects. Left to the
// built-in operator, an over-wide shift of the promoted operand would be
// undefined behaviour. The compiler rejects an over-wide shift outright when
// the count is a literal; this guard covers the run-time count it cannot see.
//
// They are templates on the count's type, and that is load-bearing: with a
// fixed `uint8_t` count, `b LSHIFT 4` is ambiguous. This overload would match
// the first argument exactly and convert the second, while the built-in
// `int << int` converts the first (binary to uint8_t) and matches the second,
// and neither is better in both positions. A template is exact in both and
// wins outright.
//
// Does:    shifts an octet left or right; eight or more positions gives zero.
// When:    LSHIFT and RSHIFT on a `binary` operand.
// Expects: a: the octet. shift: the count, any integer type, not negative.
// Returns: the shifted octet.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// Applies to: operator<<, operator>>
template <class I, class = std::enable_if_t<std::is_integral_v<I>>>
constexpr binary operator<<(binary a, I shift) noexcept {
    return shift >= 8 ? binary()
                      : binary(static_cast<uint8_t>((static_cast<unsigned>(a.v) << shift) & 0xFFu));
}
template <class I, class = std::enable_if_t<std::is_integral_v<I>>>
constexpr binary operator>>(binary a, I shift) noexcept {
    return shift >= 8 ? binary()
                      : binary(static_cast<uint8_t>(static_cast<unsigned>(a.v) >> shift));
}
