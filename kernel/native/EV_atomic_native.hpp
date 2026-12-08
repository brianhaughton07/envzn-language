// EV_atomic_native.hpp — C11 atomic shims behind the
// AtomicBool / AtomicInt8..64 / AtomicUint8..64 / AtomicChar /
// AtomicByte Envzn kernel classes.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Each Envzn AtomicX class holds an `UNSAFE.HANDLE native` field
// pointing at a heap-allocated `_Atomic T` value. The five operations
// (create / destroy / load / store / cas) are declared once per type.
// The byte and char classes have their own functions over the same
// storage as the unsigned integer of their width, because a FOREIGN
// BIND names one Envzn parameter type per C function.
//
// Position: global scope, not inside `namespace ENVZN { ... }`.
// ENVZN.hpp includes this outside the namespace, alongside the other
// `*_native.hpp` headers, so the functions have the C linkage a
// FOREIGN BIND expects.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. One comment per operation
// below covers every type T (bool, i8..i64, u8..u64, byte, char8/16/32); each uses
// C11's default sequentially-consistent ordering.
#pragma once

// Read two ways: by EV_atomic_native.c as C11 and by ENVZN.hpp as
// C++. The includes are ones that parse in both, and the
// `extern "C"` block is wrapped in `__cplusplus` so the C
// compilation never sees it.
#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#include <stdbool.h>
#endif

    /* Does:    allocates an atomic T holding `initial`.
       When:    an AtomicX class's INIT, for its UNSAFE.HANDLE.
       Expects: initial: the starting value.
       Returns: the handle.
       Frees:   nothing. The caller ends it with the matching _destroy.
       Fails:   never returns NULL.
       Panics:  out of memory only.
       Applies to: ev_atomic_<T>_create */

    /* Does:    frees an atomic T.
       When:    the AtomicX object's end of life.
       Expects: h: a handle from the matching _create, unused by other threads.
       Returns: nothing.
       Frees:   the atomic.
       Fails:   never.
       Panics:  never.
       Applies to: ev_atomic_<T>_destroy */

    /* Does:    atomically reads the value.
       When:    AtomicX.load.
       Expects: h: a live handle.
       Returns: the current value.
       Frees:   nothing.
       Fails:   never.
       Panics:  never.
       Applies to: ev_atomic_<T>_load */

    /* Does:    atomically writes `v`.
       When:    AtomicX.store.
       Expects: h: a live handle. v: the new value.
       Returns: nothing.
       Frees:   nothing.
       Fails:   never.
       Panics:  never.
       Applies to: ev_atomic_<T>_store */

    /* Does:    sets `desired` only if the value equals `expected` (strong compare-and-swap).
       When:    AtomicX.compareExchange.
       Expects: h: a live handle. expected, desired: values of T.
       Returns: true swapped, false not (the value differed).
       Frees:   nothing.
       Fails:   false when the value differed; it never fails spuriously.
       Panics:  never.
       Applies to: ev_atomic_<T>_cas */

    // ── Bool ────────────────────────────────────────────────────────
    void* ev_atomic_bool_create(bool initial);
    void  ev_atomic_bool_destroy(void* h);
    bool  ev_atomic_bool_load(void* h);
    void  ev_atomic_bool_store(void* h, bool v);
    bool  ev_atomic_bool_cas(void* h, bool expected, bool desired);

    // ── Int8 ────────────────────────────────────────────────────────
    void*    ev_atomic_i8_create(int8_t initial);
    void     ev_atomic_i8_destroy(void* h);
    int8_t   ev_atomic_i8_load(void* h);
    void     ev_atomic_i8_store(void* h, int8_t v);
    bool     ev_atomic_i8_cas(void* h, int8_t expected, int8_t desired);

    // ── Int16 ───────────────────────────────────────────────────────
    void*    ev_atomic_i16_create(int16_t initial);
    void     ev_atomic_i16_destroy(void* h);
    int16_t  ev_atomic_i16_load(void* h);
    void     ev_atomic_i16_store(void* h, int16_t v);
    bool     ev_atomic_i16_cas(void* h, int16_t expected, int16_t desired);

    // ── Int32 ───────────────────────────────────────────────────────
    void*    ev_atomic_i32_create(int32_t initial);
    void     ev_atomic_i32_destroy(void* h);
    int32_t  ev_atomic_i32_load(void* h);
    void     ev_atomic_i32_store(void* h, int32_t v);
    bool     ev_atomic_i32_cas(void* h, int32_t expected, int32_t desired);

    // ── Int64 ───────────────────────────────────────────────────────
    void*    ev_atomic_i64_create(int64_t initial);
    void     ev_atomic_i64_destroy(void* h);
    int64_t  ev_atomic_i64_load(void* h);
    void     ev_atomic_i64_store(void* h, int64_t v);
    bool     ev_atomic_i64_cas(void* h, int64_t expected, int64_t desired);

    // ── Uint8 (also backs AtomicByte) ───────────────────────────────
    void*    ev_atomic_u8_create(uint8_t initial);
    void     ev_atomic_u8_destroy(void* h);
    uint8_t  ev_atomic_u8_load(void* h);
    void     ev_atomic_u8_store(void* h, uint8_t v);
    bool     ev_atomic_u8_cas(void* h, uint8_t expected, uint8_t desired);

    // ── Uint16 ──────────────────────────────────────────────────────
    void*    ev_atomic_u16_create(uint16_t initial);
    void     ev_atomic_u16_destroy(void* h);
    uint16_t ev_atomic_u16_load(void* h);
    void     ev_atomic_u16_store(void* h, uint16_t v);
    bool     ev_atomic_u16_cas(void* h, uint16_t expected, uint16_t desired);

    // ── Uint32 (also backs AtomicChar) ──────────────────────────────
    void*    ev_atomic_u32_create(uint32_t initial);
    void     ev_atomic_u32_destroy(void* h);
    uint32_t ev_atomic_u32_load(void* h);
    void     ev_atomic_u32_store(void* h, uint32_t v);
    bool     ev_atomic_u32_cas(void* h, uint32_t expected, uint32_t desired);

    // ── Uint64 ──────────────────────────────────────────────────────
    void*    ev_atomic_u64_create(uint64_t initial);
    void     ev_atomic_u64_destroy(void* h);
    uint64_t ev_atomic_u64_load(void* h);
    void     ev_atomic_u64_store(void* h, uint64_t v);
    bool     ev_atomic_u64_cas(void* h, uint64_t expected, uint64_t desired);

    // ── Byte (uint8 alias surface for AtomicByte) ──────────────────
    void*    ev_atomic_byte_create(uint8_t initial);
    void     ev_atomic_byte_destroy(void* h);
    uint8_t  ev_atomic_byte_load(void* h);
    void     ev_atomic_byte_store(void* h, uint8_t v);
    bool     ev_atomic_byte_cas(void* h, uint8_t expected, uint8_t desired);

    // ── Char8 (uint8 transport, char8_t storage) ───────────────────
    void*    ev_atomic_char8_create(uint8_t initial);
    void     ev_atomic_char8_destroy(void* h);
    uint8_t  ev_atomic_char8_load(void* h);
    void     ev_atomic_char8_store(void* h, uint8_t v);
    bool     ev_atomic_char8_cas(void* h, uint8_t expected, uint8_t desired);

    // ── Char16 (uint16 transport, char16_t storage) ────────────────
    void*    ev_atomic_char16_create(uint16_t initial);
    void     ev_atomic_char16_destroy(void* h);
    uint16_t ev_atomic_char16_load(void* h);
    void     ev_atomic_char16_store(void* h, uint16_t v);
    bool     ev_atomic_char16_cas(void* h, uint16_t expected, uint16_t desired);

    // ── Char32 (uint32 transport, char32_t storage) ────────────────
    void*    ev_atomic_char32_create(uint32_t initial);
    void     ev_atomic_char32_destroy(void* h);
    uint32_t ev_atomic_char32_load(void* h);
    void     ev_atomic_char32_store(void* h, uint32_t v);
    bool     ev_atomic_char32_cas(void* h, uint32_t expected, uint32_t desired);

#ifdef __cplusplus
}  // extern "C"
#endif
