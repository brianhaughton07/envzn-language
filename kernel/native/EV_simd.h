// EV_simd.h — the kernel's lane vocabulary: the one sanctioned SIMD header.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Explicit SIMD in the kernel is written here and nowhere else
// (simd-v1-hidden-substrate-design.md §B1, decision D4). A kernel .c that needs a
// vector operation includes this header and spells it with the operations below,
// so there is one vocabulary, not one per file. Today it holds the `uint8` lanes
// only, which the byte search (EV_bytescan.c) and the UTF-8 codec's block
// classifier (EV_utf_simd.c) are written in; simd-v1 adds its float and integer
// lanes to this same file.
//
// C11, no C++, no external dependency, `static inline` only (there is no .c). It
// is never visible to Envzn source and ENVZN.hpp does not include it: only the
// kernel's .c files and the native oracles do.
//
// THE PATH IS CHOSEN AT COMPILE TIME from what the architecture guarantees, as
// EV_utf_simd.c chose it: NEON on arm64, SSE2 on x86-64 (and the SSSE3 table
// lookup when the compiler is told SSSE3 is there). There is no run-time
// dispatch and no -march flag of its own. Anything else, or -DEV_SIMD_SCALAR,
// defines no lanes at all, and each user takes its scalar loop. What is defined:
//
//   EV_SIMD_NEON / EV_SIMD_SSE2   the target's lanes are in use
//   EV_SIMD_U8X16                 the uint8 lanes exist (either target)
//   EV_SIMD_U8X16_LOOKUP          ev_u8x16_lookup16 exists (NEON, or SSE2 with SSSE3)
//
// A COMPARE RESULT is a lane of all ones (true) or all zeros (false). The
// bitwise operations keep that shape, and ev_u8x16_bits reads only such lanes.
//
// LOADS NEVER RUN PAST THE CALLER'S RANGE: ev_u8x16_load reads exactly 16 bytes,
// and the caller loads only when 16 remain. A tail goes to a scalar loop.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A function with one
// definition per architecture carries the block on each definition.
#ifndef EV_SIMD_H
#define EV_SIMD_H

#include <stdint.h>

#if defined(EV_SIMD_SCALAR)
/* no lanes: every user takes its scalar loop */
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define EV_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__SSE2__)
#define EV_SIMD_SSE2 1
#include <emmintrin.h>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#endif

#if defined(EV_SIMD_NEON) || defined(EV_SIMD_SSE2)
#define EV_SIMD_U8X16 1
#endif
#if defined(EV_SIMD_NEON) || (defined(EV_SIMD_SSE2) && defined(__SSSE3__))
#define EV_SIMD_U8X16_LOOKUP 1
#endif

/* ── uint8 x 16 ──────────────────────────────────────────────────────────── */

#if defined(EV_SIMD_NEON)

typedef uint8x16_t ev_u8x16;

// Bits per lane in ev_u8x16_bits's result, as a shift: lane i is bits
// [4i, 4i + 4). NEON has no movemask; a narrowing shift is the cheapest form.
#define EV_U8X16_LANE_SHIFT 2

// Does:    loads 16 bytes. NEON: vld1q_u8.
// When:    once per 16-byte block.
// Expects: p: 16 readable bytes, any alignment.
// Returns: the lanes, lane i = p[i].
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_load(const uint8_t* p) { return vld1q_u8(p); }

// Does:    one byte in every lane. NEON: vdupq_n_u8.
// When:    setting up a compare, outside the block loop.
// Expects: nothing.
// Returns: the lanes, each b.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_splat(uint8_t b) { return vdupq_n_u8(b); }

// Does:    lane-wise a == b. NEON: vceqq_u8.
// When:    testing lanes against a byte.
// Expects: nothing.
// Returns: a compare result (all ones where equal).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_eq(ev_u8x16 a, ev_u8x16 b) { return vceqq_u8(a, b); }

// Does:    lane-wise unsigned a < b. NEON: vcltq_u8.
// When:    a threshold test (a byte below a bound, a high bit).
// Expects: nothing.
// Returns: a compare result (all ones where a < b, both read unsigned).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lt(ev_u8x16 a, ev_u8x16 b) { return vcltq_u8(a, b); }

// Does:    lane-wise a | b. NEON: vorrq_u8.
// When:    joining compare results.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_or(ev_u8x16 a, ev_u8x16 b) { return vorrq_u8(a, b); }

// Does:    lane-wise a & b. NEON: vandq_u8.
// When:    joining compare results, or masking bits.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_and(ev_u8x16 a, ev_u8x16 b) { return vandq_u8(a, b); }

// Does:    lane-wise ~a. NEON: vmvnq_u8.
// When:    inverting a compare result.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_not(ev_u8x16 a) { return vmvnq_u8(a); }

// Does:    each lane's low four bits. NEON: and with 0x0F.
// When:    the index of a nibble table lookup.
// Expects: nothing.
// Returns: the lanes, each in [0, 16).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lo_nibble(ev_u8x16 a) { return vandq_u8(a, vdupq_n_u8(0x0F)); }

// Does:    each lane's high four bits, shifted down. NEON: vshrq_n_u8 by 4.
// When:    the index of a nibble table lookup.
// Expects: nothing.
// Returns: the lanes, each in [0, 16).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_hi_nibble(ev_u8x16 a) { return vshrq_n_u8(a, 4); }

// Does:    a 16-entry table lookup per lane: lane i = table[idx[i]]. NEON:
//          vqtbl1q_u8.
// When:    classifying bytes by nibble.
// Expects: idx: every lane in [0, 16) (a nibble).
// Returns: the looked-up lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lookup16(ev_u8x16 table, ev_u8x16 idx) { return vqtbl1q_u8(table, idx); }

// Does:    packs a compare result into an integer, EV_U8X16_LANE_SHIFT bits per
//          lane, lane 0 lowest. NEON: a narrowing shift by 4 (vshrn_n_u16) keeps
//          one nibble per lane.
// When:    after a block's compares, to test for any match and find the first.
// Expects: m: a compare result (each lane all ones or all zeros).
// Returns: 0 when no lane is set; otherwise nonzero (see ev_u8x16_first).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline uint64_t ev_u8x16_bits(ev_u8x16 m) {
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(m), 4)), 0);
}

#elif defined(EV_SIMD_SSE2)

typedef __m128i ev_u8x16;

// Bits per lane in ev_u8x16_bits's result, as a shift: one bit per lane.
#define EV_U8X16_LANE_SHIFT 0

// Does:    loads 16 bytes. SSE2: an unaligned load.
// When:    once per 16-byte block.
// Expects: p: 16 readable bytes, any alignment.
// Returns: the lanes, lane i = p[i].
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_load(const uint8_t* p) {
    return _mm_loadu_si128((const __m128i*)(const void*)p);
}

// Does:    one byte in every lane. SSE2: _mm_set1_epi8.
// When:    setting up a compare, outside the block loop.
// Expects: nothing.
// Returns: the lanes, each b.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_splat(uint8_t b) { return _mm_set1_epi8((char)b); }

// Does:    lane-wise a == b. SSE2: _mm_cmpeq_epi8.
// When:    testing lanes against a byte.
// Expects: nothing.
// Returns: a compare result (all ones where equal).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_eq(ev_u8x16 a, ev_u8x16 b) { return _mm_cmpeq_epi8(a, b); }

// Does:    lane-wise unsigned a < b. SSE2 compares signed only, so both sides
//          have their sign bit flipped first, which orders them as unsigned.
// When:    a threshold test (a byte below a bound, a high bit).
// Expects: nothing.
// Returns: a compare result (all ones where a < b, both read unsigned).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lt(ev_u8x16 a, ev_u8x16 b) {
    const __m128i s = _mm_set1_epi8((char)0x80);
    return _mm_cmplt_epi8(_mm_xor_si128(a, s), _mm_xor_si128(b, s));
}

// Does:    lane-wise a | b. SSE2: _mm_or_si128.
// When:    joining compare results.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_or(ev_u8x16 a, ev_u8x16 b) { return _mm_or_si128(a, b); }

// Does:    lane-wise a & b. SSE2: _mm_and_si128.
// When:    joining compare results, or masking bits.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_and(ev_u8x16 a, ev_u8x16 b) { return _mm_and_si128(a, b); }

// Does:    lane-wise ~a. SSE2: xor with all ones.
// When:    inverting a compare result.
// Expects: nothing.
// Returns: the lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_not(ev_u8x16 a) { return _mm_xor_si128(a, _mm_set1_epi8((char)0xFF)); }

// Does:    each lane's low four bits. SSE2: and with 0x0F.
// When:    the index of a nibble table lookup.
// Expects: nothing.
// Returns: the lanes, each in [0, 16).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lo_nibble(ev_u8x16 a) { return _mm_and_si128(a, _mm_set1_epi8(0x0F)); }

// Does:    each lane's high four bits, shifted down. SSE2 has no byte shift: a
//          16-bit shift, then the bits that crossed from the next lane are masked.
// When:    the index of a nibble table lookup.
// Expects: nothing.
// Returns: the lanes, each in [0, 16).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_hi_nibble(ev_u8x16 a) {
    return _mm_and_si128(_mm_srli_epi16(a, 4), _mm_set1_epi8(0x0F));
}

#if defined(EV_SIMD_U8X16_LOOKUP)
// Does:    a 16-entry table lookup per lane: lane i = table[idx[i]]. SSSE3:
//          _mm_shuffle_epi8 (pshufb).
// When:    classifying bytes by nibble.
// Expects: idx: every lane in [0, 16) (a nibble; pshufb zeroes a lane whose
//          index has its high bit set, which a nibble never has).
// Returns: the looked-up lanes.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline ev_u8x16 ev_u8x16_lookup16(ev_u8x16 table, ev_u8x16 idx) { return _mm_shuffle_epi8(table, idx); }
#endif

// Does:    packs a compare result into an integer, one bit per lane, lane 0
//          lowest. SSE2: _mm_movemask_epi8.
// When:    after a block's compares, to test for any match and find the first.
// Expects: m: a compare result (each lane all ones or all zeros).
// Returns: 0 when no lane is set; otherwise nonzero (see ev_u8x16_first).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline uint64_t ev_u8x16_bits(ev_u8x16 m) { return (uint64_t)(uint32_t)_mm_movemask_epi8(m); }

#endif

#if defined(EV_SIMD_U8X16)
// Does:    the index of the lowest set lane in an ev_u8x16_bits result.
// When:    a block's bits were nonzero: the first match in the block.
// Expects: bits: nonzero, from ev_u8x16_bits.
// Returns: the lane index, in [0, 16).
// Frees:   nothing.
// Fails:   never.
// Panics:  never (bits == 0 is outside the contract: ctz of 0 is undefined).
static inline unsigned ev_u8x16_first(uint64_t bits) {
    return (unsigned)__builtin_ctzll(bits) >> EV_U8X16_LANE_SHIFT;
}
#endif

#endif // EV_SIMD_H
