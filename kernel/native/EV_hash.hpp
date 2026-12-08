// EV_hash.hpp — the hash combiner.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// One function: the combiner used when a class has several fields that
// contribute to its hash. Hashing itself is Hasher.ev, in Envzn.
//
// This file has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// The compiler generates a `Hashable.hash()` for a multi-field class by
// chaining this over the fields, each field's hash feeding the next. The
// constant `0x9e3779b9` is the fractional part of the golden ratio, chosen for
// how well it mixes bits. EV_hash_native.h has the same arithmetic in C.
//
// Does:    mixes hash `h2` into running hash `h1`; order matters.
// When:    the generated Hashable.hash() of a multi-field class.
// Expects: h1: the hash so far. h2: the next field's hash.
// Returns: the combined hash, wrapping in uint64.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// C-EQUIVALENT (#117): ev_hash_combine in EV_hash_native.c. Delete with the C++ backend at stage 10.
inline uint64_t ev_hash_combine(uint64_t h1, uint64_t h2) {
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
}
