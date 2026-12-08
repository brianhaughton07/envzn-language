// EV_utf_simd.c — the kernel's own UTF-8 <-> UTF-32 engine (see EV_utf_simd.h).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C11 with no dependency: it replaced a vendored C++ library
// (2026-12-01; docs/specifications-drafted/kernel-utf-codec-design.md).
//
// ARCHITECTURE. One portable scalar core, plus a vector front end chosen at
// COMPILE time from what the architecture guarantees: NEON on arm64, SSE2 on
// x86-64. There is no run-time dispatch and no -march flag. -DEV_UTF_SIMD_SCALAR
// forces the scalar core everywhere, so the oracle proves it on every host.
//
// THE FAST PATHS ARE ALL ASCII PATHS. Decode classifies 16 bytes at a time into a
// mask of the bytes with their high bit set; an all-ASCII block is widened whole,
// and otherwise the ASCII bytes before the first non-ASCII byte are widened and
// that one character goes to the validator. Below 16 bytes, 8- and 4-byte word
// tests do the same without intrinsics. Encode and the length count work in
// blocks of 8 and 4 values. Text made mostly of multi-byte characters runs
// through the scalar validator; that is the speed trade the design accepts.
//
// VALIDITY IS DECIDED IN TWO PLACES ONLY: ev_utf_simd_decode_one (decode) and
// ev_utf_simd_encode_one (encode). Every fast path handles ASCII, which needs no
// decision.
//
// NO OVER-READ, NO OVER-WRITE. A 16-byte load happens only when 16 bytes remain;
// an 8- or 4-byte word load only when 8 or 4 remain. Every store is checked
// against dstcap.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A function with one
// definition per architecture carries the block on each definition.

#include "EV_utf_simd.h"

#include <string.h>

#if defined(EV_UTF_SIMD_SCALAR)
/* the scalar core alone */
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define EV_UTF_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__SSE2__)
#define EV_UTF_SIMD_SSE2 1
#include <emmintrin.h>
#endif

#if defined(EV_UTF_SIMD_NEON) || defined(EV_UTF_SIMD_SSE2)
#define EV_UTF_SIMD_VECTOR 1
#endif

/* ── word tests: plain C, every target ───────────────────────────────────── */

// Does:    whether 8 bytes are all below 0x80.
// When:    decode's 8-byte step, below one 16-byte block.
// Expects: p: 8 readable bytes, any alignment.
// Returns: 1 all ASCII, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_utf_simd_bytes_ascii8(const uint8_t* p) {
    uint64_t w;
    memcpy(&w, p, sizeof w);
    return (w & 0x8080808080808080ull) == 0;
}

// Does:    whether 4 bytes are all below 0x80.
// When:    decode's 4-byte step, below 8 bytes.
// Expects: p: 4 readable bytes, any alignment.
// Returns: 1 all ASCII, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_utf_simd_bytes_ascii4(const uint8_t* p) {
    uint32_t w;
    memcpy(&w, p, sizeof w);
    return (w & 0x80808080u) == 0;
}

// Does:    widens k bytes to k code points.
// When:    decode's 8- and 4-byte steps; the scalar widen16.
// Expects: p: k readable bytes, each below 0x80. d: k writable values. k <= 16.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_widen_n(const uint8_t* p, uint32_t* d, size_t k) {
    for (size_t i = 0; i < k; ++i) {
        d[i] = p[i];
    }
}

/* ── the validators: the only places validity is decided ────────────────── */

// Does:    validates and decodes the one UTF-8 character at s (table 3-7: the
//          second byte's range depends on the lead, which rejects overlong forms,
//          surrogates and values past U+10FFFF without decoding first).
// When:    decode, at every byte the ASCII paths did not take.
// Expects: s: avail >= 1 readable bytes. cp: one writable value.
// Returns: the bytes consumed (1-4), with *cp set; 0 when invalid.
// Frees:   nothing.
// Fails:   0: a byte that cannot lead, a bad continuation, or a character cut
//          short by the end of the window. *cp is untouched on 0.
// Panics:  never.
static size_t ev_utf_simd_decode_one(const uint8_t* s, size_t avail, uint32_t* cp) {
    const uint8_t b0 = s[0];
    if (b0 < 0x80) {
        *cp = b0;
        return 1;
    }
    if (b0 < 0xC2) {                       /* a continuation byte, or the overlong C0/C1 */
        return 0;
    }
    if (b0 < 0xE0) {
        if (avail < 2 || (s[1] & 0xC0) != 0x80) {
            return 0;
        }
        *cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        return 2;
    }
    if (b0 < 0xF0) {
        if (avail < 3) {
            return 0;
        }
        const uint8_t lo = b0 == 0xE0 ? 0xA0 : 0x80;   /* E0: below A0 is overlong */
        const uint8_t hi = b0 == 0xED ? 0x9F : 0xBF;   /* ED: above 9F is a surrogate */
        if (s[1] < lo || s[1] > hi || (s[2] & 0xC0) != 0x80) {
            return 0;
        }
        *cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (uint32_t)(s[2] & 0x3F);
        return 3;
    }
    if (b0 < 0xF5) {
        if (avail < 4) {
            return 0;
        }
        const uint8_t lo = b0 == 0xF0 ? 0x90 : 0x80;   /* F0: below 90 is overlong */
        const uint8_t hi = b0 == 0xF4 ? 0x8F : 0xBF;   /* F4: above 8F is past U+10FFFF */
        if (s[1] < lo || s[1] > hi || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) {
            return 0;
        }
        *cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
              ((uint32_t)(s[2] & 0x3F) << 6) | (uint32_t)(s[3] & 0x3F);
        return 4;
    }
    return 0;                              /* F5..FF never lead */
}

// Does:    validates and encodes one value as UTF-8. Below 0x800 with room for
//          two bytes it writes both and counts one or two (no branch between them).
// When:    encode, at every value the ASCII block path did not take.
// Expects: d: room writable bytes; bytes past the count returned are scratch.
// Returns: the bytes written (1-4); 0 when refused.
// Frees:   nothing.
// Fails:   0: a surrogate, a value past U+10FFFF, or room too small for it.
//          Nothing is written on 0.
// Panics:  never.
static inline size_t ev_utf_simd_encode_one(uint32_t c, uint8_t* d, size_t room) {
    if (c < 0x800) {
        if (room >= 2) {
            /* 1 or 2 bytes without a branch between them, so text that mixes ASCII
               with 2-byte letters (Cyrillic, Greek, Hebrew, Arabic) does not
               mispredict. For an ASCII value d[1] is written but not counted: it
               lies inside room, and the next value overwrites it. */
            d[0] = (uint8_t)(c < 0x80 ? c : (0xC0 | (c >> 6)));
            d[1] = (uint8_t)(0x80 | (c & 0x3F));
            return 1 + (size_t)(c >= 0x80);
        }
        if (c < 0x80 && room == 1) {
            d[0] = (uint8_t)c;
            return 1;
        }
        return 0;
    }
    if (c < 0x10000) {
        if ((c >= 0xD800 && c <= 0xDFFF) || room < 3) {
            return 0;
        }
        d[0] = (uint8_t)(0xE0 | (c >> 12));
        d[1] = (uint8_t)(0x80 | ((c >> 6) & 0x3F));
        d[2] = (uint8_t)(0x80 | (c & 0x3F));
        return 3;
    }
    if (c > 0x10FFFF || room < 4) {
        return 0;
    }
    d[0] = (uint8_t)(0xF0 | (c >> 18));
    d[1] = (uint8_t)(0x80 | ((c >> 12) & 0x3F));
    d[2] = (uint8_t)(0x80 | ((c >> 6) & 0x3F));
    d[3] = (uint8_t)(0x80 | (c & 0x3F));
    return 4;
}

/* ── block helpers: one definition per architecture ─────────────────────── */

#if defined(EV_UTF_SIMD_NEON)

// Does:    the 16-bit mask of the bytes in p[0..16) whose high bit is set; bit i
//          is byte i. NEON: an arithmetic shift spreads each high bit over its
//          byte, a weight per lane picks one bit, and two horizontal adds pack them.
// When:    decode, once per 16-byte block.
// Expects: p: 16 readable bytes, any alignment.
// Returns: the mask; 0 when the block is all ASCII.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline uint32_t ev_utf_simd_class_mask16(const uint8_t* p) {
    const uint8x16_t v = vld1q_u8(p);
    const uint8x16_t hi = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(v), 7));
    const uint8x8_t w = vcreate_u8(0x8040201008040201ull);
    const uint8x16_t bits = vandq_u8(hi, vcombine_u8(w, w));
    return (uint32_t)vaddv_u8(vget_low_u8(bits)) | ((uint32_t)vaddv_u8(vget_high_u8(bits)) << 8);
}

// Does:    widens the 16 bytes at p to 16 code points at d. NEON: two widening
//          moves per half.
// When:    decode, for an all-ASCII block or the ASCII prefix of one.
// Expects: p: 16 readable bytes. d: 16 writable values (the caller checks dstcap).
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_widen16(const uint8_t* p, uint32_t* d) {
    const uint8x16_t v = vld1q_u8(p);
    const uint16x8_t lo = vmovl_u8(vget_low_u8(v));
    const uint16x8_t hi = vmovl_u8(vget_high_u8(v));
    vst1q_u32(d, vmovl_u16(vget_low_u16(lo)));
    vst1q_u32(d + 4, vmovl_u16(vget_high_u16(lo)));
    vst1q_u32(d + 8, vmovl_u16(vget_low_u16(hi)));
    vst1q_u32(d + 12, vmovl_u16(vget_high_u16(hi)));
}

// Does:    whether the 8 values at p are all below 0x80. NEON: OR two quads, then
//          a horizontal max.
// When:    encode and the narrowing copy, once per 8 values.
// Expects: p: 8 readable values.
// Returns: 1 all ASCII, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_utf_simd_values_ascii8(const uint32_t* p) {
    return vmaxvq_u32(vorrq_u32(vld1q_u32(p), vld1q_u32(p + 4))) < 0x80;
}

// Does:    narrows the 8 values at p, each below 0x80, to 8 bytes at d. NEON: two
//          narrowing moves.
// When:    after ev_utf_simd_values_ascii8 said yes.
// Expects: p: 8 readable values below 0x80. d: 8 writable bytes.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_narrow8(const uint32_t* p, uint8_t* d) {
    const uint16x8_t h = vcombine_u16(vmovn_u32(vld1q_u32(p)), vmovn_u32(vld1q_u32(p + 4)));
    vst1_u8(d, vmovn_u16(h));
}

// Does:    the UTF-8 byte length of the n values at p, and the OR of them all.
//          NEON: per lane 1 plus three compares, accumulated pairwise into 64 bits.
// When:    ev_utf_simd_utf8_length and ev_utf_simd_utf8_length_ascii.
// Expects: p: n readable values. or_acc: one writable value.
// Returns: the byte count; *or_acc = the OR of every value (0 for n == 0).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static uint64_t ev_utf_simd_length_blocks(const uint32_t* p, size_t n, uint32_t* or_acc) {
    uint64x2_t acc = vdupq_n_u64(0);
    uint32x4_t orv = vdupq_n_u32(0);
    const uint32x4_t one = vdupq_n_u32(1);
    const uint32x4_t t2 = vdupq_n_u32(0x80), t3 = vdupq_n_u32(0x800), t4 = vdupq_n_u32(0x10000);
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const uint32x4_t v = vld1q_u32(p + i);
        uint32x4_t len = one;
        len = vsubq_u32(len, vcgeq_u32(v, t2));       /* a true compare is all ones: subtracting adds 1 */
        len = vsubq_u32(len, vcgeq_u32(v, t3));
        len = vsubq_u32(len, vcgeq_u32(v, t4));
        acc = vpadalq_u32(acc, len);
        orv = vorrq_u32(orv, v);
    }
    uint64_t total = vaddvq_u64(acc);
    uint32_t o = vgetq_lane_u32(orv, 0) | vgetq_lane_u32(orv, 1) | vgetq_lane_u32(orv, 2) | vgetq_lane_u32(orv, 3);
    for (; i < n; ++i) {
        const uint32_t c = p[i];
        total += 1u + (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
        o |= c;
    }
    *or_acc = o;
    return total;
}

#elif defined(EV_UTF_SIMD_SSE2)

// Does:    the 16-bit mask of the bytes in p[0..16) whose high bit is set; bit i
//          is byte i. SSE2: one movemask.
// When:    decode, once per 16-byte block.
// Expects: p: 16 readable bytes, any alignment.
// Returns: the mask; 0 when the block is all ASCII.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline uint32_t ev_utf_simd_class_mask16(const uint8_t* p) {
    return (uint32_t)_mm_movemask_epi8(_mm_loadu_si128((const __m128i*)(const void*)p));
}

// Does:    widens the 16 bytes at p to 16 code points at d. SSE2: unpack with
//          zero, twice.
// When:    decode, for an all-ASCII block or the ASCII prefix of one.
// Expects: p: 16 readable bytes. d: 16 writable values (the caller checks dstcap).
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_widen16(const uint8_t* p, uint32_t* d) {
    const __m128i z = _mm_setzero_si128();
    const __m128i v = _mm_loadu_si128((const __m128i*)(const void*)p);
    const __m128i lo = _mm_unpacklo_epi8(v, z);
    const __m128i hi = _mm_unpackhi_epi8(v, z);
    _mm_storeu_si128((__m128i*)(void*)d, _mm_unpacklo_epi16(lo, z));
    _mm_storeu_si128((__m128i*)(void*)(d + 4), _mm_unpackhi_epi16(lo, z));
    _mm_storeu_si128((__m128i*)(void*)(d + 8), _mm_unpacklo_epi16(hi, z));
    _mm_storeu_si128((__m128i*)(void*)(d + 12), _mm_unpackhi_epi16(hi, z));
}

// Does:    whether the 8 values at p are all below 0x80. SSE2: OR two quads, clear
//          the low 7 bits, and test the rest for zero.
// When:    encode and the narrowing copy, once per 8 values.
// Expects: p: 8 readable values.
// Returns: 1 all ASCII, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_utf_simd_values_ascii8(const uint32_t* p) {
    const __m128i v = _mm_or_si128(_mm_loadu_si128((const __m128i*)(const void*)p),
                                   _mm_loadu_si128((const __m128i*)(const void*)(p + 4)));
    const __m128i high = _mm_and_si128(v, _mm_set1_epi32(~0x7F));
    return _mm_movemask_epi8(_mm_cmpeq_epi8(high, _mm_setzero_si128())) == 0xFFFF;
}

// Does:    narrows the 8 values at p, each below 0x80, to 8 bytes at d. SSE2: two
//          saturating packs, which are exact below 0x80.
// When:    after ev_utf_simd_values_ascii8 said yes.
// Expects: p: 8 readable values below 0x80. d: 8 writable bytes.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_narrow8(const uint32_t* p, uint8_t* d) {
    const __m128i w = _mm_packs_epi32(_mm_loadu_si128((const __m128i*)(const void*)p),
                                      _mm_loadu_si128((const __m128i*)(const void*)(p + 4)));
    _mm_storel_epi64((__m128i*)(void*)d, _mm_packus_epi16(w, w));
}

// Does:    the UTF-8 byte length of the n values at p, and the OR of them all.
//          SSE2: unsigned compares made from signed ones by flipping the sign
//          bit; each block's counts are widened into 64-bit lanes.
// When:    ev_utf_simd_utf8_length and ev_utf_simd_utf8_length_ascii.
// Expects: p: n readable values. or_acc: one writable value.
// Returns: the byte count; *or_acc = the OR of every value (0 for n == 0).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static uint64_t ev_utf_simd_length_blocks(const uint32_t* p, size_t n, uint32_t* or_acc) {
    const __m128i z = _mm_setzero_si128();
    const __m128i sign = _mm_set1_epi32((int)0x80000000u);
    const __m128i one = _mm_set1_epi32(1);
    const __m128i t2 = _mm_set1_epi32((int)(0x7Fu ^ 0x80000000u));     /* c >= 0x80    <=>  c > 0x7F */
    const __m128i t3 = _mm_set1_epi32((int)(0x7FFu ^ 0x80000000u));
    const __m128i t4 = _mm_set1_epi32((int)(0xFFFFu ^ 0x80000000u));
    __m128i acc = z, orv = z;
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(p + i));
        const __m128i s = _mm_xor_si128(v, sign);
        __m128i len = one;
        len = _mm_sub_epi32(len, _mm_cmpgt_epi32(s, t2));
        len = _mm_sub_epi32(len, _mm_cmpgt_epi32(s, t3));
        len = _mm_sub_epi32(len, _mm_cmpgt_epi32(s, t4));
        acc = _mm_add_epi64(acc, _mm_unpacklo_epi32(len, z));
        acc = _mm_add_epi64(acc, _mm_unpackhi_epi32(len, z));
        orv = _mm_or_si128(orv, v);
    }
    uint64_t lanes[2];
    uint32_t ors[4];
    _mm_storeu_si128((__m128i*)(void*)lanes, acc);
    _mm_storeu_si128((__m128i*)(void*)ors, orv);
    uint64_t total = lanes[0] + lanes[1];
    uint32_t o = ors[0] | ors[1] | ors[2] | ors[3];
    for (; i < n; ++i) {
        const uint32_t c = p[i];
        total += 1u + (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
        o |= c;
    }
    *or_acc = o;
    return total;
}

#else /* the scalar core */

// Does:    whether the 8 values at p are all below 0x80. Scalar: OR them.
// When:    encode and the narrowing copy, once per 8 values.
// Expects: p: 8 readable values.
// Returns: 1 all ASCII, 0 not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline int ev_utf_simd_values_ascii8(const uint32_t* p) {
    return (p[0] | p[1] | p[2] | p[3] | p[4] | p[5] | p[6] | p[7]) < 0x80;
}

// Does:    narrows the 8 values at p, each below 0x80, to 8 bytes at d. Scalar.
// When:    after ev_utf_simd_values_ascii8 said yes.
// Expects: p: 8 readable values below 0x80. d: 8 writable bytes.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline void ev_utf_simd_narrow8(const uint32_t* p, uint8_t* d) {
    for (size_t i = 0; i < 8; ++i) {
        d[i] = (uint8_t)p[i];
    }
}

// Does:    the UTF-8 byte length of the n values at p, and the OR of them all.
//          Scalar: one value at a time.
// When:    ev_utf_simd_utf8_length and ev_utf_simd_utf8_length_ascii.
// Expects: p: n readable values. or_acc: one writable value.
// Returns: the byte count; *or_acc = the OR of every value (0 for n == 0).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static uint64_t ev_utf_simd_length_blocks(const uint32_t* p, size_t n, uint32_t* or_acc) {
    uint64_t total = 0;
    uint32_t o = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t c = p[i];
        total += 1u + (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
        o |= c;
    }
    *or_acc = o;
    return total;
}

#endif

/* ── the five functions (contracts in EV_utf_simd.h) ─────────────────────── */

/* The contract is in EV_utf_simd.h. */
int64_t ev_utf_simd_decode(const uint8_t* src, size_t n, uint32_t* dst, size_t dstcap) {
    if (n == 0) {
        return 0;
    }
    if (src == NULL || dst == NULL || dstcap < n) {
        return -1;
    }
    size_t i = 0;   /* bytes read */
    size_t o = 0;   /* code points written; o <= i always, since a character is at least one byte */
#if defined(EV_UTF_SIMD_VECTOR)
    while (n - i >= 16 && dstcap - o >= 16) {
        const uint32_t m = ev_utf_simd_class_mask16(src + i);
        if (m == 0) {
            ev_utf_simd_widen16(src + i, dst + o);
            i += 16;
            o += 16;
            continue;
        }
        /* Widen the whole block, commit only the ASCII prefix before the first
           high-bit byte, and hand that one character to the validator. */
        const unsigned k = (unsigned)__builtin_ctz(m);
        if (k > 0) {
            ev_utf_simd_widen16(src + i, dst + o);
            i += k;
            o += k;
        }
        uint32_t cp;
        const size_t len = ev_utf_simd_decode_one(src + i, n - i, &cp);
        if (len == 0) {
            return -1;
        }
        dst[o++] = cp;
        i += len;
    }
#endif
    while (i < n) {
        if (n - i >= 8 && ev_utf_simd_bytes_ascii8(src + i)) {
            ev_utf_simd_widen_n(src + i, dst + o, 8);
            i += 8;
            o += 8;
            continue;
        }
        if (n - i >= 4 && ev_utf_simd_bytes_ascii4(src + i)) {
            ev_utf_simd_widen_n(src + i, dst + o, 4);
            i += 4;
            o += 4;
            continue;
        }
        uint32_t cp;
        const size_t len = ev_utf_simd_decode_one(src + i, n - i, &cp);
        if (len == 0) {
            return -1;
        }
        dst[o++] = cp;
        i += len;
    }
    return (int64_t)o;
}

/* The contract is in EV_utf_simd.h. */
int64_t ev_utf_simd_encode(const uint32_t* src, size_t n, uint8_t* dst, size_t dstcap) {
    if (n == 0) {
        return 0;
    }
    if (src == NULL || dst == NULL) {
        return -1;
    }
    size_t i = 0;   /* values read */
    size_t o = 0;   /* bytes written; o <= dstcap always */
    while (i < n) {
        if (n - i >= 8) {
            if (ev_utf_simd_values_ascii8(src + i)) {
                if (dstcap - o < 8) {
                    return -1;
                }
                ev_utf_simd_narrow8(src + i, dst + o);
                i += 8;
                o += 8;
                continue;
            }
            /* Not an ASCII block: encode these 8 one by one before testing again,
               so text with no ASCII pays one block test per 8 values. When the worst
               case (8 values x 4 bytes) fits, the room passed is the constant 4: the
               validator is the same function, and its room checks fold away. */
            const size_t end = i + 8;
            if (dstcap - o >= 32) {
                for (; i < end; ++i) {
                    const size_t w = ev_utf_simd_encode_one(src[i], dst + o, 4);
                    if (w == 0) {
                        return -1;
                    }
                    o += w;
                }
            } else {
                for (; i < end; ++i) {
                    const size_t w = ev_utf_simd_encode_one(src[i], dst + o, dstcap - o);
                    if (w == 0) {
                        return -1;
                    }
                    o += w;
                }
            }
            continue;
        }
        const size_t w = ev_utf_simd_encode_one(src[i], dst + o, dstcap - o);
        if (w == 0) {
            return -1;
        }
        o += w;
        ++i;
    }
    return (int64_t)o;
}

/* The contract is in EV_utf_simd.h. */
int64_t ev_utf_simd_utf8_length(const uint32_t* src, size_t n) {
    if (n == 0 || src == NULL) {
        return 0;
    }
    uint32_t ignored;
    return (int64_t)ev_utf_simd_length_blocks(src, n, &ignored);
}

/* The contract is in EV_utf_simd.h. */
int64_t ev_utf_simd_utf8_length_ascii(const uint32_t* src, size_t n, int* all_ascii) {
    if (n == 0 || src == NULL) {
        *all_ascii = 1;
        return 0;
    }
    uint32_t o = 0;
    const uint64_t total = ev_utf_simd_length_blocks(src, n, &o);
    *all_ascii = o < 0x80;
    return (int64_t)total;
}

/* The contract is in EV_utf_simd.h. */
int64_t ev_utf_simd_narrow_ascii(const uint32_t* src, size_t n, uint8_t* dst, size_t dstcap) {
    if (n == 0) {
        return 0;
    }
    if (src == NULL || dst == NULL || dstcap < n) {
        return -1;
    }
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        if (!ev_utf_simd_values_ascii8(src + i)) {
            return -1;
        }
        ev_utf_simd_narrow8(src + i, dst + i);
    }
    for (; i < n; ++i) {
        if (src[i] >= 0x80) {
            return -1;
        }
        dst[i] = (uint8_t)src[i];
    }
    return (int64_t)n;
}
