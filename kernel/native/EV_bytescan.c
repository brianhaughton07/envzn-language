// EV_bytescan.c — the first byte in, or not in, a small set (see EV_bytescan.h).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C11 with no dependency. Its vector operations are the uint8 lanes of
// EV_simd.h, the kernel's one SIMD vocabulary (simd-v1 §B1, D4).
//
// ARCHITECTURE. One portable scalar core, plus a vector front end chosen at
// COMPILE time by EV_simd.h: NEON on arm64, SSE2 on x86-64 (with the SSSE3 table
// lookup when the compiler targets it). There is no run-time dispatch.
// -DEV_SIMD_SCALAR forces the scalar core everywhere, so the oracle proves it on
// every host.
//
// ONE CLASSIFIER, CHOSEN BY THE SET'S SIZE k (json-codec-design.md §2.1):
//   k <= 4       a chain of four byte compares, OR-ed (the set's bytes repeated to
//                fill four), plus the unsigned `below` compare for first_in. Every
//                JSON set is here: `"` and `\`, the four whitespace bytes.
//   5 <= k <= 16 nibble tables: a byte's low nibble picks a row of set bits, its
//                high nibble picks the bit, so membership is two table lookups per
//                half of the high nibble (vqtbl1q_u8 on NEON, pshufb on SSSE3).
//                The tables hold the whole 256-bit set, so the test is exact for
//                any set; k <= 16 is where it pays. x86 without SSSE3 has no
//                lookup, and takes the 256-entry table for this size.
//   k > 16       the scalar 256-entry membership table.
// first_not_in is the same classification inverted.
//
// NO OVER-READ. A 16-byte load happens only when 16 bytes remain before n; the
// tail goes to the scalar loop. Nothing outside [src + start, src + n) and
// [set, set + k) is read. Nothing is allocated: the tables are on the stack.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.

#include "EV_bytescan.h"
#include "EV_simd.h"

#include <string.h>

/* ── k <= 4: the compare chain ───────────────────────────────────────────── */

// Does:    scans src[i, n) for the first byte whose membership in {s[0..4)} or
//          in [0, below) differs from invert: invert 0 finds the first byte that
//          is a member or below below; invert 1 the first that is neither.
//          Vector: four compares and an unsigned less-than per 16 bytes.
// When:    both exports, for a set of at most four bytes.
// Expects: 0 <= i. src: n readable bytes. s: four bytes (the set, its first byte
//          repeated to fill four). below 0 for no threshold.
// Returns: the absolute index found, or n.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int64_t ev_bytescan_chain(const uint8_t* src, int64_t i, int64_t n,
                                        const uint8_t s[4], uint8_t below, int invert) {
#if defined(EV_SIMD_U8X16)
    const ev_u8x16 c0 = ev_u8x16_splat(s[0]), c1 = ev_u8x16_splat(s[1]);
    const ev_u8x16 c2 = ev_u8x16_splat(s[2]), c3 = ev_u8x16_splat(s[3]);
    const ev_u8x16 bl = ev_u8x16_splat(below);
    for (; n - i >= 16; i += 16) {
        const ev_u8x16 v = ev_u8x16_load(src + i);
        ev_u8x16 m = ev_u8x16_or(ev_u8x16_or(ev_u8x16_eq(v, c0), ev_u8x16_eq(v, c1)),
                                 ev_u8x16_or(ev_u8x16_eq(v, c2), ev_u8x16_eq(v, c3)));
        m = ev_u8x16_or(m, ev_u8x16_lt(v, bl));
        if (invert) {
            m = ev_u8x16_not(m);
        }
        const uint64_t bits = ev_u8x16_bits(m);
        if (bits != 0) {
            return i + (int64_t)ev_u8x16_first(bits);
        }
    }
#endif
    for (; i < n; ++i) {
        const uint8_t x = src[i];
        const int hit = (x == s[0]) | (x == s[1]) | (x == s[2]) | (x == s[3]) | (x < below);
        if (hit != invert) {
            return i;
        }
    }
    return n;
}

/* ── 5 <= k <= 16: nibble tables (where the target has a table lookup) ────── */

#if defined(EV_SIMD_U8X16_LOOKUP)

// A byte x is in the set when lo0[x & 15] has bit (x >> 4) set, for x >> 4 below 8,
// or lo1[x & 15] has bit (x >> 4) - 8 set, for the rest. hi0 and hi1 turn the high
// nibble into that bit, or into 0 for the other half, so one AND per half decides.
typedef struct {
    uint8_t lo0[16];
    uint8_t lo1[16];
} ev_bytescan_nibbles;

static const uint8_t ev_bytescan_hi0[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                            0, 0, 0, 0, 0, 0, 0, 0};
static const uint8_t ev_bytescan_hi1[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                                            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};

// Does:    fills the nibble tables with the k bytes of set.
// When:    once per call, before a nibble scan.
// Expects: t: writable. set: k readable bytes.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static void ev_bytescan_nibbles_build(ev_bytescan_nibbles* t, const uint8_t* set, int64_t k) {
    memset(t, 0, sizeof *t);
    for (int64_t j = 0; j < k; ++j) {
        const uint8_t x = set[j];
        t->lo0[x & 15] |= ev_bytescan_hi0[x >> 4];
        t->lo1[x & 15] |= ev_bytescan_hi1[x >> 4];
    }
}

// Does:    whether x is in the set the tables hold; the scalar form of the lookup.
// When:    the tail of a nibble scan (fewer than 16 bytes).
// Expects: t: built by ev_bytescan_nibbles_build.
// Returns: 1 a member, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_bytescan_nibbles_member(const ev_bytescan_nibbles* t, uint8_t x) {
    return ((t->lo0[x & 15] & ev_bytescan_hi0[x >> 4]) | (t->lo1[x & 15] & ev_bytescan_hi1[x >> 4])) != 0;
}

// Does:    as ev_bytescan_chain, for a set held in nibble tables. Vector: four
//          16-entry lookups, two ANDs, an OR and a compare per 16 bytes.
// When:    both exports, for a set of 5 to 16 bytes.
// Expects: 0 <= i. src: n readable bytes. set: k readable bytes. below 0 for no
//          threshold.
// Returns: the absolute index found, or n.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int64_t ev_bytescan_nibble(const uint8_t* src, int64_t i, int64_t n,
                                         const uint8_t* set, int64_t k, uint8_t below, int invert) {
    ev_bytescan_nibbles t;
    ev_bytescan_nibbles_build(&t, set, k);
    const ev_u8x16 l0 = ev_u8x16_load(t.lo0), l1 = ev_u8x16_load(t.lo1);
    const ev_u8x16 h0 = ev_u8x16_load(ev_bytescan_hi0), h1 = ev_u8x16_load(ev_bytescan_hi1);
    const ev_u8x16 zero = ev_u8x16_splat(0), bl = ev_u8x16_splat(below);
    for (; n - i >= 16; i += 16) {
        const ev_u8x16 v = ev_u8x16_load(src + i);
        const ev_u8x16 lo = ev_u8x16_lo_nibble(v), hi = ev_u8x16_hi_nibble(v);
        const ev_u8x16 r = ev_u8x16_or(ev_u8x16_and(ev_u8x16_lookup16(l0, lo), ev_u8x16_lookup16(h0, hi)),
                                       ev_u8x16_and(ev_u8x16_lookup16(l1, lo), ev_u8x16_lookup16(h1, hi)));
        ev_u8x16 m = ev_u8x16_or(ev_u8x16_not(ev_u8x16_eq(r, zero)), ev_u8x16_lt(v, bl));
        if (invert) {
            m = ev_u8x16_not(m);
        }
        const uint64_t bits = ev_u8x16_bits(m);
        if (bits != 0) {
            return i + (int64_t)ev_u8x16_first(bits);
        }
    }
    for (; i < n; ++i) {
        const uint8_t x = src[i];
        const int hit = ev_bytescan_nibbles_member(&t, x) | (x < below);
        if (hit != invert) {
            return i;
        }
    }
    return n;
}

#endif

/* ── the scalar 256-entry table ──────────────────────────────────────────── */

// Does:    as ev_bytescan_chain, for a set held in a 256-entry membership table,
//          one byte at a time.
// When:    both exports, for a set of more than 16 bytes, or 5 to 16 where the
//          target has no table lookup (scalar builds, x86 without SSSE3).
// Expects: 0 <= i. src: n readable bytes. set: k readable bytes. below 0 for no
//          threshold.
// Returns: the absolute index found, or n.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static int64_t ev_bytescan_table(const uint8_t* src, int64_t i, int64_t n,
                                 const uint8_t* set, int64_t k, uint8_t below, int invert) {
    uint8_t table[256];
    memset(table, 0, sizeof table);
    for (int64_t j = 0; j < k; ++j) {
        table[set[j]] = 1;
    }
    for (; i < n; ++i) {
        const uint8_t x = src[i];
        const int hit = table[x] | (x < below);
        if (hit != invert) {
            return i;
        }
    }
    return n;
}

/* ── the two exports (contracts in EV_bytescan.h) ────────────────────────── */

// Does:    the scan both exports share: picks the classifier by k (header above).
// When:    ev_bytescan_first_in (invert 0) and ev_bytescan_first_not_in (invert 1).
// Expects: as the exports; k >= 1, or k == 0 with below > 0 and invert 0.
// Returns: the absolute index found, or n.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int64_t ev_bytescan_scan(const uint8_t* src, int64_t start, int64_t n,
                                       const uint8_t* set, int64_t k, uint8_t below, int invert) {
    if (k <= 4) {
        /* The set's first byte repeated to fill four. An empty set (first_in with a
           threshold only) uses 0, which is below `below`, so it adds no match. */
        const uint8_t f = k > 0 ? set[0] : 0;
        const uint8_t s[4] = {f, k > 1 ? set[1] : f, k > 2 ? set[2] : f, k > 3 ? set[3] : f};
        return ev_bytescan_chain(src, start, n, s, below, invert);
    }
#if defined(EV_SIMD_U8X16_LOOKUP)
    if (k <= 16) {
        return ev_bytescan_nibble(src, start, n, set, k, below, invert);
    }
#endif
    return ev_bytescan_table(src, start, n, set, k, below, invert);
}

/* The contract is in EV_bytescan.h. */
int64_t ev_bytescan_first_in(const uint8_t* src, int64_t start, int64_t n,
                             const uint8_t* set, int64_t k, uint8_t below) {
    if (start >= n || (k <= 0 && below == 0)) {
        return n;
    }
    return ev_bytescan_scan(src, start, n, set, k < 0 ? 0 : k, below, 0);
}

/* The contract is in EV_bytescan.h. */
int64_t ev_bytescan_first_not_in(const uint8_t* src, int64_t start, int64_t n,
                                 const uint8_t* set, int64_t k) {
    if (start >= n) {
        return n;
    }
    if (k <= 0) {
        return start;
    }
    return ev_bytescan_scan(src, start, n, set, k, 0, 1);
}
