/* bytescanOracle.c — the kernel's byte search (EV_bytescan.c) against a plain scalar loop
 * written here.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ByteBufferView.find_first_of / find_first_not_of and Json's ByteScanner (skipIn, scanTo) go
 * through these two functions. The suite runs this file twice: as `bytescan` (the NEON or SSE2
 * front end of the host) and as `bytescan.scalar` (-DEV_SIMD_SCALAR, the portable core). What is
 * pinned, each against the reference loop:
 *   - EXHAUSTIVELY over the shapes the vector paths switch on: every set size 0-20 and 256
 *     (so the compare chain, the nibble tables and the 256-entry table, and each boundary
 *     between them), every tail length 0-127 (n - start: whole blocks and every remainder),
 *     every start offset 0-15, and every match position in the window, plus no match;
 *   - first_in without a threshold, first_in with one (the threshold byte planted at every
 *     position too, and bytes at or above 0x80 everywhere, which a signed compare would take
 *     for "below"), and first_not_in;
 *   - the window is honoured: a byte before start, or at or after n, that would match is never
 *     reported, and start >= n finds nothing;
 *   - NO READ PAST n: every exhaustive case also runs with the window's last byte at the end of
 *     a page whose successor is PROT_NONE, so a load past n faults (the sanitizer builds also
 *     see the set, which is a heap block of exactly k bytes);
 *   - 200,000 random cases: random sets (sizes 0-40 and 256), random below, dense and sparse
 *     matches, random windows.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "EV_bytescan.h"
#include "ev_oracle.h"

/* The reference: one byte at a time, the obvious way. */
static int64_t ref_first_in(const uint8_t *src, int64_t start, int64_t n, const uint8_t *set,
                            int64_t k, uint8_t below) {
    for (int64_t i = start; i < n; ++i) {
        if (src[i] < below) return i;
        for (int64_t j = 0; j < k; ++j) {
            if (set[j] == src[i]) return i;
        }
    }
    return n;
}

static int64_t ref_first_not_in(const uint8_t *src, int64_t start, int64_t n, const uint8_t *set,
                                int64_t k) {
    for (int64_t i = start; i < n; ++i) {
        int member = 0;
        for (int64_t j = 0; j < k; ++j) {
            if (set[j] == src[i]) { member = 1; break; }
        }
        if (!member) return i;
    }
    return n;
}

/* xorshift64*, seeded: the same cases every run. */
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1Dull;
}

/* Mismatches are counted per group and the first few printed; each group is one EV_CHECK. */
static long group_bad = 0;
static void note(const char *what, int64_t got, int64_t want, int64_t k, int64_t start, int64_t n,
                 int below) {
    if (got == want) return;
    if (group_bad++ < 8) {
        fprintf(stderr, "  %s k=%lld start=%lld n=%lld below=%d: got %lld, want %lld\n", what,
                (long long)k, (long long)start, (long long)n, below, (long long)got, (long long)want);
    }
}

/* A set of k distinct bytes, as a heap block of exactly k bytes. k == 256 is every byte. The
   bytes are spread over both halves of the byte range, so a set mixes high nibbles above and
   below 8, and bytes at or above 0x80. */
static uint8_t *make_set(int k, uint8_t present[256]) {
    uint8_t *set = malloc(k > 0 ? (size_t)k : 1);
    memset(present, 0, 256);
    for (int j = 0; j < k; ++j) {
        uint8_t b;
        do { b = (uint8_t)rng(); } while (present[b] && k < 256);
        if (k == 256) b = (uint8_t)j;
        present[b] = 1;
        set[j] = b;
    }
    return set;
}

/* A byte not in the set and at or above `below`, preferring the high half; -1 when none. */
static int pick_outside(const uint8_t present[256], int below) {
    for (int t = 0; t < 512; ++t) {
        int b = (int)(0x80 + (rng() & 0x7F));
        if (t >= 256) b = (int)(rng() & 0xFF);
        if (!present[b] && b >= below) return b;
    }
    for (int b = 255; b >= below; --b) {
        if (!present[b]) return b;
    }
    return -1;
}

/* The page-guarded buffer: `page` writable bytes, then a PROT_NONE page. */
static uint8_t *guard_base;
static size_t guard_page;

static void guard_setup(void) {
    guard_page = (size_t)sysconf(_SC_PAGESIZE);
    void *p = mmap(NULL, 2 * guard_page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "bytescanOracle: mmap failed\n");
        exit(2);
    }
    guard_base = p;
    if (mprotect(guard_base + guard_page, guard_page, PROT_NONE) != 0) {
        fprintf(stderr, "bytescanOracle: mprotect failed\n");
        exit(2);
    }
}

enum { FN_IN, FN_IN_BELOW, FN_NOT_IN, FN_COUNT };
static const char *fn_name[FN_COUNT] = {"first_in", "first_in+below", "first_not_in"};

/* Runs one window two ways: in a heap block with poison around it (bytes that would match
   before start and after n), and with its last byte at the end of the guarded page. */
static void run_window(int fn, const uint8_t *win, int64_t start, int64_t len, const uint8_t *set,
                       int64_t k, uint8_t below, const uint8_t *poison16) {
    const int64_t n = start + len;
    /* a plain buffer: start bytes of poison, the window, 16 bytes of poison after n (the
       guarded copy below is what catches a read past n; this one catches a byte past n, or
       before start, that is read and reported) */
    static uint8_t h[16 + 128 + 16];
    for (int64_t i = 0; i < start; ++i) h[i] = poison16[i & 15];
    memcpy(h + start, win, (size_t)len);
    memcpy(h + n, poison16, 16);
    /* guarded: the window ends at the page end; the bytes before start are poison too */
    uint8_t *g = guard_base + guard_page - n;
    for (int64_t i = 0; i < start; ++i) g[i] = poison16[i & 15];
    memcpy(g + start, win, (size_t)len);

    int64_t want, got_h, got_g;
    if (fn == FN_NOT_IN) {
        want = ref_first_not_in(h, start, n, set, k);
        got_h = ev_bytescan_first_not_in(h, start, n, set, k);
        got_g = ev_bytescan_first_not_in(g, start, n, set, k);
    } else {
        want = ref_first_in(h, start, n, set, k, below);
        got_h = ev_bytescan_first_in(h, start, n, set, k, below);
        got_g = ev_bytescan_first_in(g, start, n, set, k, below);
    }
    note(fn_name[fn], got_h, want, k, start, n, below);
    note(fn_name[fn], got_g, want, k, start, n, below);
}

/* Every set size, tail length, start offset and match position. */
static void exhaustive(void) {
    static const int sizes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                                18, 19, 20, 256};
    uint8_t win[128];
    uint8_t poison[16];
    for (size_t si = 0; si < sizeof sizes / sizeof sizes[0]; ++si) {
        const int k = sizes[si];
        uint8_t present[256];
        uint8_t *set = make_set(k, present);
        for (int fn = 0; fn < FN_COUNT; ++fn) {
            group_bad = 0;
            long cases = 0;
            const uint8_t below = fn == FN_IN_BELOW ? (uint8_t)0x20 : 0;
            /* the filler: what the window holds where nothing is planted */
            int filler, planted;
            if (fn == FN_NOT_IN) {
                filler = -1;                                /* members, cycling through the set */
                planted = pick_outside(present, 0);         /* a non-member */
            } else {
                filler = pick_outside(present, below);      /* matches nothing */
                planted = -1;                               /* a member, cycling through the set */
            }
            /* poison matches: a member (first_in) or a non-member (first_not_in) */
            for (int i = 0; i < 16; ++i) {
                if (fn == FN_NOT_IN) poison[i] = planted >= 0 ? (uint8_t)planted : 0;
                else poison[i] = k > 0 ? set[i % k] : (uint8_t)0;
            }
            for (int64_t len = 0; len < 128; ++len) {
                for (int64_t start = 0; start < 16; ++start) {
                    /* the plain window: no match (or, when no filler exists, whatever the set gives) */
                    for (int64_t i = 0; i < len; ++i) {
                        if (filler >= 0) win[i] = (uint8_t)filler;
                        else win[i] = k > 0 ? set[i % k] : (uint8_t)rng();
                    }
                    run_window(fn, win, start, len, set, k, below, poison);
                    cases++;
                    /* one planted match at every position, and a second match after it */
                    for (int64_t p = 0; p < len; ++p) {
                        uint8_t save = win[p];
                        uint8_t m;
                        if (fn == FN_NOT_IN) {
                            if (planted < 0) break;
                            m = (uint8_t)planted;
                        } else if (fn == FN_IN_BELOW && (p & 1)) {
                            m = (uint8_t)(p % 0x20);                /* a byte below the threshold */
                        } else {
                            if (k == 0) continue;
                            m = set[p % k];
                        }
                        win[p] = m;
                        int64_t q = p + 1 + (int64_t)(rng() % 20);
                        uint8_t save2 = 0;
                        if (q < len) { save2 = win[q]; win[q] = m; }
                        run_window(fn, win, start, len, set, k, below, poison);
                        cases++;
                        if (q < len) win[q] = save2;
                        win[p] = save;
                    }
                }
            }
            EV_CHECK(group_bad == 0, "exhaustive %s k=%d: %ld of %ld cases differ", fn_name[fn], k,
                     group_bad, cases);
        }
        free(set);
    }
}

/* start >= n, an empty set, a NULL set with k == 0. */
static void edges(void) {
    uint8_t buf[64];
    for (int i = 0; i < 64; ++i) buf[i] = (uint8_t)(0x41 + i);
    const uint8_t set[2] = {0x41, 0x50};
    EV_CHECK(ev_bytescan_first_in(buf, 64, 64, set, 2, 0) == 64, "start == n finds nothing");
    EV_CHECK(ev_bytescan_first_in(buf, 70, 64, set, 2, 0xFF) == 64, "start > n returns n");
    EV_CHECK(ev_bytescan_first_not_in(buf, 64, 64, set, 2) == 64, "not_in: start == n finds nothing");
    EV_CHECK(ev_bytescan_first_not_in(buf, 70, 64, set, 2) == 64, "not_in: start > n returns n");
    EV_CHECK(ev_bytescan_first_in(buf, 0, 64, NULL, 0, 0) == 64, "empty set, no threshold: n");
    EV_CHECK(ev_bytescan_first_in(buf, 3, 64, NULL, 0, 0x50) == 3, "empty set: the threshold alone");
    EV_CHECK(ev_bytescan_first_in(buf, 20, 64, NULL, 0, 0x50) == 64, "empty set: nothing below");
    EV_CHECK(ev_bytescan_first_not_in(buf, 5, 64, NULL, 0) == 5, "not_in, empty set: start");
    EV_CHECK(ev_bytescan_first_in(buf, 1, 64, set, 2, 0) == 15, "first_in finds 0x50 at 15");
    EV_CHECK(ev_bytescan_first_in(buf, 0, 64, set, 2, 0) == 0, "first_in finds 0x41 at 0");
    /* a high byte is never below a low threshold (the compare is unsigned) */
    uint8_t hi[48];
    memset(hi, 0xC3, sizeof hi);
    EV_CHECK(ev_bytescan_first_in(hi, 0, 48, set, 2, 0x20) == 48, "0xC3 is not below 0x20");
    hi[40] = 0x1F;
    EV_CHECK(ev_bytescan_first_in(hi, 0, 48, set, 2, 0x20) == 40, "0x1F is below 0x20");
    EV_CHECK(ev_bytescan_first_in(hi, 0, 48, set, 2, 0xFF) == 0, "0xC3 is below 0xFF");
}

/* Random sets, thresholds, contents and windows. */
static void randomized(void) {
    enum { CASES = 200000, CAP = 300 };
    uint8_t buf[CAP];
    group_bad = 0;
    for (long c = 0; c < CASES; ++c) {
        int k = (int)(rng() % 41);
        if (rng() % 50 == 0) k = 256;
        uint8_t present[256];
        uint8_t *set = make_set(k, present);
        const int64_t n = (int64_t)(rng() % CAP);
        const int64_t start = n > 0 ? (int64_t)(rng() % (uint64_t)(n + 1)) : 0;
        /* dense: drawn from the set plus three others; sparse: mostly one outside byte */
        const int dense = (int)(rng() & 1);
        const int outside = pick_outside(present, 0);
        for (int64_t i = 0; i < n; ++i) {
            uint64_t r = rng();
            if (k > 0 && (dense ? (r % 4 != 0) : (r % 97 == 0))) buf[i] = set[(r >> 8) % (uint64_t)k];
            else if (outside >= 0 && !dense) buf[i] = (uint8_t)outside;
            else buf[i] = (uint8_t)(r >> 16);
        }
        const uint8_t below = (rng() & 1) ? (uint8_t)(rng() % 0x30) : (uint8_t)rng();
        note("random first_in", ev_bytescan_first_in(buf, start, n, set, k, below),
             ref_first_in(buf, start, n, set, k, below), k, start, n, below);
        note("random first_in (no below)", ev_bytescan_first_in(buf, start, n, set, k, 0),
             ref_first_in(buf, start, n, set, k, 0), k, start, n, 0);
        note("random first_not_in", ev_bytescan_first_not_in(buf, start, n, set, k),
             ref_first_not_in(buf, start, n, set, k), k, start, n, 0);
        free(set);
    }
    EV_CHECK(group_bad == 0, "randomized: %ld of %d cases differ", group_bad, 3 * CASES);
}

int main(void) {
    guard_setup();
    edges();
    exhaustive();
    randomized();
    return ev_oracle_finish("bytescan");
}
