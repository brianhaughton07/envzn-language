/* EV_hash_native.h — the multi-field hash combiner, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The compiler generates a `Hashable.hash()` for a multi-field class by chaining
 * this over the fields, one at a time. It is the C equivalent of
 * `ENVZN::ev_hash_combine` (EV_hash.hpp). The two never meet at link: that one is
 * in namespace ENVZN and mangled, this one is the unmangled C symbol.
 *
 * The same arithmetic, bit for bit: h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2)),
 * all in uint64 and wrapping. Not symmetric. C99 `inline`, as EV_numeric_native.h:
 * it sits on every multi-field hash, and out of line it measured 20% slower.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_HASH_NATIVE_H
#define EV_HASH_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    mixes hash `h2` into running hash `h1`; order matters.
   When:    the generated Hashable.hash() of a multi-field class.
   Expects: h1: the hash so far. h2: the next field's hash.
   Returns: the combined hash, wrapping in uint64.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
inline uint64_t ev_hash_combine(uint64_t h1, uint64_t h2) {
    return h1 ^ (h2 + (uint64_t)0x9e3779b9u + (h1 << 6) + (h1 >> 2));
}

#ifdef __cplusplus
}
#endif

#endif /* EV_HASH_NATIVE_H */
