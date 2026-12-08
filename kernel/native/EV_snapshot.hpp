// EV_snapshot.hpp — rendering for the SNAPSHOT debug aid.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// A `SNAPSHOT` statement dumps every variable in scope at one point in the
// program. The compiler turns it into one `_ev_snapshot_render(stream, <var>)`
// call per variable; this file provides that function.
//
// Only code built with `-debug` (and not `-prod`) uses it. In an ordinary build
// nothing calls into this header.
//
// It has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`, after EV_format.hpp, so the stream operator for a
// String is visible to the test below. The system headers it needs (<ostream>,
// <type_traits>, <utility>) come from ENVZN.hpp's includes at global scope;
// never include them here, because this file is read inside a namespace.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// A compile-time test: is `os << v` well-formed for T? It is true for a kernel
// type with a stream operator in scope (notably `_ev_unique<String>`, through
// EV_format.hpp) and false for class handles, arrays and the rest, which render
// as a placeholder instead of failing to compile.
template <typename T, typename = void>
struct _ev_snapshot_streamable : std::false_type {};
template <typename T>
struct _ev_snapshot_streamable<
    T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

// Render one value. A single `if constexpr` ladder (no overload set) keeps the
// choice unambiguous for every T:
//   - bool                       → "true" / "false"
//   - char8_t/char16_t/char32_t  → "U+<hex>" code point (these types have no
//                                  stream operator, so they are never streamed
//                                  directly)
//   - char / signed / unsigned   → the integer value (no raw control bytes)
//   - other arithmetic           → streamed as it is
//   - streamable (e.g. String)   → streamed through the operator in scope
//   - anything else              → the placeholder "<unprintable>"
//
// Does:    writes one value to a stream in its SNAPSHOT form.
// When:    once per variable of a SNAPSHOT, in a -debug build.
// Expects: os: the stream. v: the value.
// Returns: nothing.
// Frees:   nothing.
// Fails:   as the stream fails.
// Panics:  never.
template <typename T>
inline void _ev_snapshot_render(std::ostream& os, const T& v) {
    if constexpr (std::is_same_v<T, bool>) {
        os << (v ? "true" : "false");
    } else if constexpr (std::is_same_v<T, char8_t> || std::is_same_v<T, char16_t>
                         || std::is_same_v<T, char32_t> || std::is_same_v<T, wchar_t>) {
        os << "U+" << std::hex << static_cast<unsigned long long>(v) << std::dec;
    } else if constexpr (std::is_same_v<T, char> || std::is_same_v<T, signed char>
                         || std::is_same_v<T, unsigned char>) {
        os << static_cast<int>(v);
    } else if constexpr (std::is_arithmetic_v<T>) {
        os << v;
    } else if constexpr (_ev_snapshot_streamable<T>::value) {
        os << v;
    } else {
        os << "<unprintable>";
    }
}

// The one-line summary of a collection. The handle is tested before it is
// read, so an EMPTY collection prints "(empty)" and does not crash the dump.
// `P` is the collection's handle type (for example `_ev_unique<LinkedList<T>>`).
//
// Does:    writes `<header> (<n> <unit>)`, or `<header> (empty)`.
// When:    a collection variable in a SNAPSHOT.
// Expects: os: the stream. header: "<pad><name>@<Type>[params]". ptr: the
//          collection's handle, which may be EMPTY. unit: "items" or "pairs".
// Returns: nothing.
// Frees:   nothing.
// Fails:   as the stream fails.
// Panics:  never.
template <typename P>
inline void _ev_snapshot_coll(std::ostream& os, const char* header,
                              const P& ptr, const char* unit) {
    os << header;
    if (ptr) os << " (" << ev_size(_ev_self(ptr)) << " " << unit << ")\n";
    else     os << " (empty)\n";
}
