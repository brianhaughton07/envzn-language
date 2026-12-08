// intsignOracle.c — the standalone C oracle for EV_intsign_native.{h,c}.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Two independent references, and the shim is checked against both wherever both apply.
//
// (1) THE 288-BIT TWO'S-COMPLEMENT ORACLE (`big`, nine 32-bit limbs). It is deliberately a
//     DIFFERENT DERIVATION from the shim's: the shim reasons in sign-plus-magnitude with an
//     overflow flag, while this computes `s + u`, `s - u`, `u - s` and `s * u` in flat 288-bit
//     two's complement — sign-extending the signed operand, zero-extending the unsigned one,
//     and truncating the product mod 2^288, which is EXACT because the true product of a
//     128-bit and a 128-bit value needs at most 256 bits. The sign only appears at the very
//     end, when the result is compared against the destination's bounds (themselves converted
//     into the same representation) and split into sign and magnitude for the value check. So
//     the two implementations share no sign reasoning and no accumulator shape.
//
// (2) THE `__int128` REFERENCE, used wherever both operands are 64 bits or narrower — where
//     `__int128` holds every exact `+ - *` result (|s| <= 2^63 and u <= 2^64-1 gives a product
//     below 2^127). It is trivially correct there, it is fast enough for the exhaustive sweeps,
//     and running it alongside (1) on those inputs is what validates the limb code itself.
//
// Coverage:
//   * EXHAUSTIVE — every int8 x uint8 pair (65,536), every int8 x uint16 pair and every
//     int16 x uint8 pair (16,777,216 each), both operand orders, all six comparison operators
//     through all three shim families, and all four arithmetic operations into all ten
//     destination widths for the 8-bit cross.
//   * A full int16 x uint16 cross is 4,294,967,296 pairs and is NOT run; in its place every
//     int16 value is swept against a boundary-plus-stride set of uint16 values and vice versa.
//   * BOUNDARY-DRIVEN for 32/64/128 — zero, +/-1, each type's min and max, max-/+1, the signed
//     maximum as seen from the unsigned side, the unsigned value just above the signed maximum,
//     the sign bit, and 32 pseudo-random values per width from a FIXED-SEED xorshift64* so the
//     run is bit-for-bit deterministic. Every signed width is crossed with every unsigned width.
//   * The motivating case: a negative signed value against a small unsigned one, which C gets
//     backwards.
//
// <stdio.h> is here and nowhere else: the shim itself is <stdint.h>/<stdbool.h> only. Exit code
// is non-zero on any failure.
#include "EV_intsign_native.h"
#include <stdio.h>

/* ═══ counters ═══════════════════════════════════════════════════════════════════════════ */
static unsigned long long g_cases    = 0;
static unsigned long long g_failures = 0;
static int                g_reported = 0;

static void fail(const char *what) {
    g_failures++;
    if (g_reported < 25) { g_reported++; printf("FAIL: %s\n", what); }
}

/* ═══ deterministic PRNG (xorshift32, fixed seed) ════════════════════════════════════════ */
/* Marsaglia's xorshift32 with the (13, 17, 5) triple, full period over the 2^32-1 nonzero
   states. Every left shift is performed in `uint64_t` and then masked back to 32 bits, so no
   bit is ever shifted out of its operand type and no unsigned value ever wraps: the generator
   is therefore clean under `-fsanitize=integer`, which flags intentional unsigned wraparound
   as readily as it flags the accidental kind. A multiply-based mixer (splitmix64, xorshift64*)
   would have needed an explicit sanitizer exemption; this needs none, and the shim under test
   must be provable without any. */
static uint32_t g_rng = 0x1F123BB5u;
static uint32_t rnd32(void) {
    uint64_t x = (uint64_t)g_rng;
    x ^= (x << 13) & 0xFFFFFFFFu;  x &= 0xFFFFFFFFu;
    x ^= x >> 17;
    x ^= (x << 5)  & 0xFFFFFFFFu;  x &= 0xFFFFFFFFu;
    g_rng = (uint32_t)x;
    return g_rng;
}
static void rng_reset(void) { g_rng = 0x1F123BB5u; }
static unsigned __int128 rnd128(void) {
    /* Four 32-bit draws. Each shift moves a value below 2^96 up by 32 bits, so nothing is
       lost and the 128-bit type never wraps. */
    unsigned __int128 v = 0;
    int i;
    for (i = 0; i < 4; i++) v = (v << 32) | (unsigned __int128)rnd32();
    return v;
}

/* ═══ 288-bit two's-complement oracle ════════════════════════════════════════════════════ */
#define NL 9                                  /* 9 x 32 bits = 288 bits */
typedef struct { uint32_t l[NL]; } big;

static big tc_zero(void) { big r; int i; for (i = 0; i < NL; i++) r.l[i] = 0; return r; }

static big tc_from_u128(unsigned __int128 v) {
    big r = tc_zero(); int i;
    for (i = 0; i < 4; i++) { r.l[i] = (uint32_t)(v & 0xFFFFFFFFu); v >>= 32; }
    return r;                                  /* zero-extended */
}
static big tc_from_i128(__int128 v) {
    big r; int i;
    unsigned __int128 u = (unsigned __int128)v;  /* bit pattern, not a value claim */
    uint32_t fill = (v < 0) ? 0xFFFFFFFFu : 0u;
    for (i = 0; i < NL; i++) r.l[i] = fill;
    for (i = 0; i < 4; i++) { r.l[i] = (uint32_t)(u & 0xFFFFFFFFu); u >>= 32; }
    return r;                                  /* sign-extended */
}
static big tc_add(big a, big b) {
    big r = tc_zero(); uint64_t carry = 0; int i;
    for (i = 0; i < NL; i++) {
        uint64_t s = (uint64_t)a.l[i] + (uint64_t)b.l[i] + carry;
        r.l[i] = (uint32_t)(s & 0xFFFFFFFFu);
        carry  = s >> 32;
    }
    return r;                                  /* mod 2^288 */
}
static big tc_not(big a) { big r; int i; for (i = 0; i < NL; i++) r.l[i] = ~a.l[i]; return r; }
static big tc_neg(big a) {
    big one = tc_zero(); one.l[0] = 1u;
    return tc_add(tc_not(a), one);
}
static big tc_mul(big a, big b) {
    /* Schoolbook, truncated mod 2^288. Exact for our inputs: the true product of two values
       under 2^128 in magnitude needs at most 256 bits, and two's-complement multiplication is
       correct on the bit pattern regardless of sign. */
    big r = tc_zero(); int i, j;
    for (i = 0; i < NL; i++) {
        uint64_t carry = 0;
        if (a.l[i] == 0u) continue;
        for (j = 0; i + j < NL; j++) {
            uint64_t cur = (uint64_t)r.l[i + j]
                         + (uint64_t)a.l[i] * (uint64_t)b.l[j]
                         + carry;
            r.l[i + j] = (uint32_t)(cur & 0xFFFFFFFFu);
            carry      = cur >> 32;
        }
    }
    return r;
}
static int tc_is_neg(big a) { return (a.l[NL - 1] >> 31) & 1u ? 1 : 0; }
static int tc_cmp(big a, big b) {
    int na = tc_is_neg(a), nb = tc_is_neg(b); int i;
    if (na != nb) return na ? -1 : 1;
    for (i = NL - 1; i >= 0; i--) {            /* same sign: unsigned order is signed order */
        if (a.l[i] != b.l[i]) return (a.l[i] < b.l[i]) ? -1 : 1;
    }
    return 0;
}
static int tc_is_zero(big a) { int i; for (i = 0; i < NL; i++) if (a.l[i]) return 0; return 1; }
/* Split into sign + magnitude, and report whether the magnitude fits 128 bits. */
static void tc_split(big a, int *neg, unsigned __int128 *mag, int *fits) {
    big m = tc_is_neg(a) ? tc_neg(a) : a;
    int i;
    *neg = (tc_is_neg(a) && !tc_is_zero(a)) ? 1 : 0;
    *fits = 1;
    for (i = 4; i < NL; i++) if (m.l[i]) *fits = 0;
    *mag = 0;
    for (i = 3; i >= 0; i--) *mag = (*mag << 32) | (unsigned __int128)m.l[i];
}

/* ═══ operations, destinations ═══════════════════════════════════════════════════════════ */
enum { OP_ADD = 0, OP_SUB, OP_RSUB, OP_MUL, OP_N };
enum { C_EQ = 0, C_NE, C_LT, C_LE, C_GT, C_GE, C_N };
static const char *const OPNAME[OP_N] = { "s+u", "s-u", "u-s", "s*u" };
static const char *const CNAME[C_N]   = { "==", "!=", "<", "<=", ">", ">=" };

static big tc_exact(int op, __int128 s, unsigned __int128 u) {
    big S = tc_from_i128(s), U = tc_from_u128(u);
    switch (op) {
        case OP_ADD:  return tc_add(S, U);
        case OP_SUB:  return tc_add(S, tc_neg(U));
        case OP_RSUB: return tc_add(U, tc_neg(S));
        default:      return tc_mul(S, U);
    }
}

typedef struct { int status; int neg; unsigned __int128 mag; } outcome;

static unsigned __int128 absmag_i128(__int128 s) {
    if (s >= 0) return (unsigned __int128)s;
    if (s == EV_INTSIGN_I128_MIN) return EV_INTSIGN_U128_HI;
    return (unsigned __int128)(-s);
}

/* One caller per destination. Two macros because `r < 0` on an unsigned destination is a
   tautological comparison the warning set rejects — the split is the warning set's doing,
   not a semantic difference. */
#define CALLER_S(dsfx, D)                                                              \
    static outcome call_##dsfx(int op, __int128 s, unsigned __int128 u) {               \
        D r = 0; int st; outcome o;                                                    \
        switch (op) {                                                                  \
            case OP_ADD:  st = ev_intsign_add_su_##dsfx (s, u, &r); break;             \
            case OP_SUB:  st = ev_intsign_sub_su_##dsfx (s, u, &r); break;             \
            case OP_RSUB: st = ev_intsign_rsub_su_##dsfx(u, s, &r); break;             \
            default:      st = ev_intsign_mul_su_##dsfx (s, u, &r); break;             \
        }                                                                              \
        o.status = st; o.neg = 0; o.mag = 0;                                           \
        if (st == EV_INTSIGN_OK) {                                                     \
            o.neg = (r < 0) ? 1 : 0;                                                   \
            o.mag = absmag_i128((__int128)r);                                          \
        }                                                                              \
        return o;                                                                      \
    }
#define CALLER_U(dsfx, D)                                                              \
    static outcome call_##dsfx(int op, __int128 s, unsigned __int128 u) {               \
        D r = 0; int st; outcome o;                                                    \
        switch (op) {                                                                  \
            case OP_ADD:  st = ev_intsign_add_su_##dsfx (s, u, &r); break;             \
            case OP_SUB:  st = ev_intsign_sub_su_##dsfx (s, u, &r); break;             \
            case OP_RSUB: st = ev_intsign_rsub_su_##dsfx(u, s, &r); break;             \
            default:      st = ev_intsign_mul_su_##dsfx (s, u, &r); break;             \
        }                                                                              \
        o.status = st; o.neg = 0; o.mag = 0;                                           \
        if (st == EV_INTSIGN_OK) o.mag = (unsigned __int128)r;                          \
        return o;                                                                      \
    }

CALLER_S(i8,   int8_t)
CALLER_S(i16,  int16_t)
CALLER_S(i32,  int32_t)
CALLER_S(i64,  int64_t)
CALLER_S(i128, __int128)
CALLER_U(u8,   uint8_t)
CALLER_U(u16,  uint16_t)
CALLER_U(u32,  uint32_t)
CALLER_U(u64,  uint64_t)
CALLER_U(u128, unsigned __int128)

typedef outcome (*callfn)(int, __int128, unsigned __int128);
typedef struct { const char *name; callfn call; big lo; big hi; } dest;
static dest G_DEST[10];
static void dest_init(void) {
    struct { const char *n; callfn f; int is_signed; unsigned __int128 maxpos; } t[10] = {
        { "int8",    call_i8,   1, 0x7Fu },
        { "int16",   call_i16,  1, 0x7FFFu },
        { "int32",   call_i32,  1, 0x7FFFFFFFu },
        { "int64",   call_i64,  1, (((unsigned __int128)1 << 63) - 1) },
        { "int128",  call_i128, 1, (EV_INTSIGN_U128_HI - 1) },
        { "uint8",   call_u8,   0, 0xFFu },
        { "uint16",  call_u16,  0, 0xFFFFu },
        { "uint32",  call_u32,  0, 0xFFFFFFFFu },
        { "uint64",  call_u64,  0, (((unsigned __int128)1 << 64) - 1) },
        { "uint128", call_u128, 0, EV_INTSIGN_U128_MAX }
    };
    int i;
    for (i = 0; i < 10; i++) {
        G_DEST[i].name = t[i].n;
        G_DEST[i].call = t[i].f;
        G_DEST[i].hi   = tc_from_u128(t[i].maxpos);
        if (t[i].is_signed) {
            /* min = -(maxpos + 1), built in the oracle's own arithmetic so no 128-bit
               negation of an extreme is needed here either. */
            G_DEST[i].lo = tc_neg(tc_from_u128(t[i].maxpos + 1));
        } else {
            G_DEST[i].lo = tc_zero();
        }
    }
}

/* ═══ the arithmetic check ═══════════════════════════════════════════════════════════════ */
static void check_arith(__int128 s, unsigned __int128 u, int op, int use_i128_ref) {
    big e = tc_exact(op, s, u);
    int d;
    /* Cross-validate the limb oracle against plain `__int128` where the latter is exact. */
    if (use_i128_ref) {
        __int128 ex;
        int rneg; unsigned __int128 rmag; int rfits;
        switch (op) {
            case OP_ADD:  ex = s + (__int128)u; break;
            case OP_SUB:  ex = s - (__int128)u; break;
            case OP_RSUB: ex = (__int128)u - s; break;
            default:      ex = s * (__int128)u; break;
        }
        tc_split(e, &rneg, &rmag, &rfits);
        g_cases++;
        if (!rfits || rneg != ((ex < 0) ? 1 : 0) || rmag != absmag_i128(ex))
            fail("oracle cross-check: limb reference disagrees with __int128 reference");
    }
    for (d = 0; d < 10; d++) {
        outcome got = G_DEST[d].call(op, s, u);
        int want_status;
        g_cases++;
        if      (tc_cmp(e, G_DEST[d].hi) > 0) want_status = EV_INTSIGN_OVERFLOW;
        else if (tc_cmp(e, G_DEST[d].lo) < 0) want_status = EV_INTSIGN_UNDERFLOW;
        else                                  want_status = EV_INTSIGN_OK;
        if (got.status != want_status) {
            printf("  (op %s -> %s, status got %d want %d)\n",
                   OPNAME[op], G_DEST[d].name, got.status, want_status);
            fail("arithmetic status");
            continue;
        }
        if (want_status == EV_INTSIGN_OK) {
            int wneg; unsigned __int128 wmag; int wfits;
            tc_split(e, &wneg, &wmag, &wfits);
            if (!wfits || got.neg != wneg || got.mag != wmag) {
                printf("  (op %s -> %s, value mismatch)\n", OPNAME[op], G_DEST[d].name);
                fail("arithmetic value");
            }
        }
    }
}

/* ═══ the comparison check ═══════════════════════════════════════════════════════════════ */
static bool shim_wide(int k, __int128 a, __int128 b) {
    switch (k) {
        case C_EQ: return ev_intsign_eq_wide(a, b);
        case C_NE: return ev_intsign_ne_wide(a, b);
        case C_LT: return ev_intsign_lt_wide(a, b);
        case C_LE: return ev_intsign_le_wide(a, b);
        case C_GT: return ev_intsign_gt_wide(a, b);
        default:   return ev_intsign_ge_wide(a, b);
    }
}
static bool shim_su(int k, __int128 s, unsigned __int128 u) {
    switch (k) {
        case C_EQ: return ev_intsign_eq_su(s, u);
        case C_NE: return ev_intsign_ne_su(s, u);
        case C_LT: return ev_intsign_lt_su(s, u);
        case C_LE: return ev_intsign_le_su(s, u);
        case C_GT: return ev_intsign_gt_su(s, u);
        default:   return ev_intsign_ge_su(s, u);
    }
}
static bool shim_us(int k, unsigned __int128 u, __int128 s) {
    switch (k) {
        case C_EQ: return ev_intsign_eq_us(u, s);
        case C_NE: return ev_intsign_ne_us(u, s);
        case C_LT: return ev_intsign_lt_us(u, s);
        case C_LE: return ev_intsign_le_us(u, s);
        case C_GT: return ev_intsign_gt_us(u, s);
        default:   return ev_intsign_ge_us(u, s);
    }
}
static bool verdict_to_bool(int k, int v) {
    switch (k) {
        case C_EQ: return v == 0;
        case C_NE: return v != 0;
        case C_LT: return v <  0;
        case C_LE: return v <= 0;
        case C_GT: return v >  0;
        default:   return v >= 0;
    }
}

/* `wide_ok` says the pair is inside the fast path's domain (the unsigned side is not a
   `uint128` value above `int128`'s maximum) — the only pairs the `_wide` family may see.
   `oracle` picks the limb reference; otherwise the exact `__int128` comparison is used, which
   is correct for every pair whose unsigned side fits `__int128`. */
static void check_cmp(__int128 s, unsigned __int128 u, int wide_ok, int oracle) {
    int v, k;
    if (oracle) {
        v = tc_cmp(tc_from_i128(s), tc_from_u128(u));
    } else {
        v = (s < (__int128)u) ? -1 : ((s > (__int128)u) ? 1 : 0);
    }
    if (oracle && u <= (unsigned __int128)EV_INTSIGN_I128_MAX) {
        int v2 = (s < (__int128)u) ? -1 : ((s > (__int128)u) ? 1 : 0);
        g_cases++;
        if (v != v2) fail("oracle cross-check: comparison references disagree");
    }
    for (k = 0; k < C_N; k++) {
        bool want = verdict_to_bool(k, v);
        g_cases += 2;
        if (shim_su(k, s, u) != want) {
            printf("  (guarded s %s u, k=%s)\n", CNAME[k], CNAME[k]);
            fail("comparison _su");
        }
        if (shim_us(k, u, s) != verdict_to_bool(k, -v)) fail("comparison _us");
        if (wide_ok) {
            g_cases++;
            if (shim_wide(k, s, (__int128)u) != want) fail("comparison _wide");
        }
    }
}

/* ═══ value sets ═════════════════════════════════════════════════════════════════════════ */
/* Boundary + fixed-seed random values for one width. Returns the count written. */
#define RND_PER_WIDTH 32
static int signed_set(int width, __int128 *out) {
    unsigned __int128 maxpos = (width == 128) ? (EV_INTSIGN_U128_HI - 1)
                                              : (((unsigned __int128)1 << (width - 1)) - 1);
    unsigned __int128 half   = maxpos + 1;                 /* 2^(width-1) */
    __int128 minv = -(__int128)maxpos - 1;
    int n = 0, i;
    out[n++] = 0;
    out[n++] = 1;
    out[n++] = -1;
    out[n++] = (__int128)maxpos;
    out[n++] = (__int128)maxpos - 1;
    out[n++] = minv;
    out[n++] = minv + 1;
    out[n++] = (__int128)(half >> 1);                       /* a mid-range positive */
    for (i = 0; i < RND_PER_WIDTH; i++) {
        unsigned __int128 ux = rnd128();
        if (width < 128) ux &= (((unsigned __int128)1 << width) - 1);
        out[n++] = (ux <= maxpos) ? (__int128)ux
                                  : (minv + (__int128)(ux - half));
    }
    return n;
}
static int unsigned_set(int width, unsigned __int128 *out) {
    unsigned __int128 umax = (width == 128) ? EV_INTSIGN_U128_MAX
                                            : ((((unsigned __int128)1 << width) - 1));
    unsigned __int128 smax = umax >> 1;                     /* that width's signed maximum */
    int n = 0, i;
    out[n++] = 0;
    out[n++] = 1;
    out[n++] = umax;
    out[n++] = umax - 1;
    out[n++] = smax;                                        /* the signed max, seen unsigned */
    out[n++] = smax + 1;                                    /* just above the signed max */
    out[n++] = smax + 2;
    out[n++] = (unsigned __int128)0xFFu;
    for (i = 0; i < RND_PER_WIDTH; i++) {
        unsigned __int128 ux = rnd128();
        if (width < 128) ux &= umax;
        out[n++] = ux;
    }
    return n;
}
#define SET_MAX (8 + RND_PER_WIDTH)

/* ═══ the motivating case ════════════════════════════════════════════════════════════════ */
static void motivating_case(void) {
    int32_t  x = -1;
    uint32_t y = 1u;
    /* What C does: the usual arithmetic conversions convert `x` to `uint32_t`, so `-1` becomes
       0xFFFFFFFF and `x < y` is FALSE. Written with the explicit cast the conversion performs,
       because `-Wsign-compare` (in -Wextra) rejects the bare mixed-sign form outright. */
    bool c_answer  = ((uint32_t)x < y);
    bool ev_fast   = ev_intsign_lt_wide((__int128)x, (__int128)y);
    bool ev_guard  = ev_intsign_lt_su((__int128)x, (unsigned __int128)y);
    bool ev_rev    = ev_intsign_gt_us((unsigned __int128)y, (__int128)x);
    printf("motivating case: int32 -1 < uint32 1\n");
    printf("  C (operand converted to unsigned) : %s   <-- wrong\n", c_answer ? "true" : "false");
    printf("  ev_intsign_lt_wide                : %s\n", ev_fast  ? "true" : "false");
    printf("  ev_intsign_lt_su                  : %s\n", ev_guard ? "true" : "false");
    printf("  ev_intsign_gt_us (reversed order)  : %s\n", ev_rev   ? "true" : "false");
    g_cases += 4;
    if (c_answer)  fail("motivating case: C was expected to get this wrong");
    if (!ev_fast)  fail("motivating case: _wide said -1 >= 1");
    if (!ev_guard) fail("motivating case: _su said -1 >= 1");
    if (!ev_rev)   fail("motivating case: _us said 1 <= -1");

    /* The same defect one width up, where the fast path is unavailable: a negative int64
       against a uint128 above int128's maximum. */
    {
        __int128 s = -1;
        unsigned __int128 u = EV_INTSIGN_U128_HI + 5u;     /* above int128's maximum */
        g_cases += 2;
        if (!ev_intsign_lt_su(s, u)) fail("uint128 guard: -1 < (2^127 + 5) said false");
        if (!ev_intsign_gt_us(u, s)) fail("uint128 guard: (2^127 + 5) > -1 said false");
    }
}

/* ═══ sweeps ═════════════════════════════════════════════════════════════════════════════ */
static void sweep_cmp_exhaustive(void) {
    int a; long b;
    /* every int8 x uint8 pair, and the reverse order inside check_cmp */
    for (a = -128; a <= 127; a++)
        for (b = 0; b <= 255; b++)
            check_cmp((__int128)a, (unsigned __int128)b, 1,
                      ((a + 128) * 256 + b) % 1021 == 0);
    /* every int8 x uint16 pair */
    for (a = -128; a <= 127; a++)
        for (b = 0; b <= 65535; b++)
            check_cmp((__int128)a, (unsigned __int128)b, 1, 0);
    /* every int16 x uint8 pair */
    for (a = -32768; a <= 32767; a++)
        for (b = 0; b <= 255; b++)
            check_cmp((__int128)a, (unsigned __int128)b, 1, 0);
}
static void sweep_cmp_16x16(void) {
    /* A full int16 x uint16 cross is 4,294,967,296 pairs. Instead: every value of one side
       against a 64-value boundary-plus-stride set of the other, in both roles. */
    uint16_t uset[64];
    int16_t  sset[64];
    int i, a; long b;
    for (i = 0; i < 64; i++) {
        static const uint16_t edge[8] = { 0, 1, 2, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFF };
        uset[i] = (i < 8) ? edge[i] : (uint16_t)(((uint32_t)(i - 8) * 1171u) & 0xFFFFu);
    }
    for (i = 0; i < 64; i++) {
        static const int16_t edge[8] = { 0, 1, -1, 32767, 32766, -32768, -32767, 255 };
        sset[i] = (i < 8) ? edge[i] : (int16_t)(((int32_t)(i - 8) * 1171) - 32768);
    }
    for (a = -32768; a <= 32767; a++)
        for (i = 0; i < 64; i++)
            check_cmp((__int128)a, (unsigned __int128)uset[i], 1, 0);
    for (b = 0; b <= 65535; b++)
        for (i = 0; i < 64; i++)
            check_cmp((__int128)sset[i], (unsigned __int128)b, 1, 0);
}
static void sweep_arith_exhaustive(void) {
    int a; long b; int op;
    for (a = -128; a <= 127; a++)
        for (b = 0; b <= 255; b++)
            for (op = 0; op < OP_N; op++)
                check_arith((__int128)a, (unsigned __int128)b, op, 1);
}
static void sweep_arith_16(void) {
    /* boundary + stride on both 16-bit sides: 256 x 256 pairs, all four ops, all ten dests */
    int16_t  sset[256];
    uint16_t uset[256];
    int i, j, op;
    for (i = 0; i < 256; i++) {
        static const int16_t edge[8] = { 0, 1, -1, 32767, 32766, -32768, -32767, 181 };
        sset[i] = (i < 8) ? edge[i] : (int16_t)(((int32_t)(i - 8) * 263) - 32768);
        uset[i] = (i < 8) ? (uint16_t)edge[i]
                          : (uint16_t)(((uint32_t)(i - 8) * 263u) & 0xFFFFu);
    }
    for (i = 0; i < 256; i++)
        for (j = 0; j < 256; j++)
            for (op = 0; op < OP_N; op++)
                check_arith((__int128)sset[i], (unsigned __int128)uset[j], op, 1);
}
static void sweep_boundary_all_widths(void) {
    static const int SW[5] = { 8, 16, 32, 64, 128 };
    static const int UW[5] = { 8, 16, 32, 64, 128 };
    __int128          sv[SET_MAX];
    unsigned __int128 uv[SET_MAX];
    int si, ui, i, j, op;
    for (si = 0; si < 5; si++) {
        for (ui = 0; ui < 5; ui++) {
            int ns, nu;
            rng_reset();                       /* determinism per width pair */
            ns = signed_set(SW[si], sv);
            nu = unsigned_set(UW[ui], uv);
            for (i = 0; i < ns; i++) {
                for (j = 0; j < nu; j++) {
                    int narrow = (SW[si] <= 64 && UW[ui] <= 64);
                    int wide_ok = (uv[j] <= (unsigned __int128)EV_INTSIGN_I128_MAX);
                    check_cmp(sv[i], uv[j], wide_ok, 1);
                    for (op = 0; op < OP_N; op++)
                        check_arith(sv[i], uv[j], op, narrow);
                }
            }
        }
    }
}

int main(void) {
    dest_init();
    motivating_case();
    printf("sweeping...\n");
    sweep_cmp_exhaustive();
    sweep_cmp_16x16();
    sweep_arith_exhaustive();
    sweep_arith_16();
    sweep_boundary_all_widths();
    printf("%s: %llu cases, %llu failures\n",
           g_failures ? "FAIL" : "PASS", g_cases, g_failures);
    return g_failures ? 1 : 0;
}
