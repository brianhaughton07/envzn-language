/* strfindOracle.c — the C oracle for the substring-search accelerator (EV_strfind_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * THE CONTRACT, as the code reads (EV_strfind_native.c / .hpp):
 *   ev_str_find{8,32}(src, start, hlen, needle, nlen) searches the VIEW
 *   src[start .. start+hlen) — `start` is the view's offset into the backing array,
 *   `hlen` the view's LENGTH (not an end index). The return value is the index of
 *   the first match RELATIVE TO THE VIEW (0 == src[start]), or -1 when there is
 *   none. nlen <= 0 returns 0 (the empty needle matches at the view start, even in
 *   an empty view); nlen > hlen returns -1. Nothing outside the view is read.
 *
 * Both functions are a performance fast path whose header promises "the same
 * answer as the pure-Envzn path for ANY needle", so this checks them against a
 * naive scan with exactly that contract: hand-picked edges (empty needle, needle
 * longer than the view, match at either end of the view, a non-zero start, a
 * repeated prefix that defeats a naive skip), every byte value as a one-byte
 * needle, find32's two paths (a needle with a code point >= 256 takes the anchor
 * scan; one confined to [0,256) takes Horspool even in a haystack full of larger
 * code points), and 200,000 seeded random cases per function. Every haystack and
 * needle is its own heap block sized exactly, so under ASan a read one past the
 * view or the needle is a report, not a lucky pass.
 */
#include "ev_oracle.h"
#include "EV_strfind_native.hpp"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static uint64_t xorshift64(void)
{
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int64_t ref8(const uint8_t *src, int64_t start, int64_t hlen, const uint8_t *nd, int64_t nlen)
{
    if (nlen <= 0) return 0;
    for (int64_t i = 0; i + nlen <= hlen; i++) {
        int64_t k = 0;
        while (k < nlen && src[start + i + k] == nd[k]) k++;
        if (k == nlen) return i;
    }
    return -1;
}

static int64_t ref32(const char32_t *src, int64_t start, int64_t hlen, const char32_t *nd, int64_t nlen)
{
    if (nlen <= 0) return 0;
    for (int64_t i = 0; i + nlen <= hlen; i++) {
        int64_t k = 0;
        while (k < nlen && src[start + i + k] == nd[k]) k++;
        if (k == nlen) return i;
    }
    return -1;
}

/* Exact-size heap copies, so ASan sees any read past the end. */
static uint8_t *dup8(const uint8_t *p, int64_t n)
{
    uint8_t *q = malloc(n > 0 ? (size_t)n : 1);
    if (n > 0) memcpy(q, p, (size_t)n);
    return q;
}

static char32_t *dup32(const char32_t *p, int64_t n)
{
    char32_t *q = malloc(n > 0 ? (size_t)n * sizeof(char32_t) : 1);
    if (n > 0) memcpy(q, p, (size_t)n * sizeof(char32_t));
    return q;
}

/* Run both the shim and the reference on exact-size copies; return the shim's
   answer and report a disagreement. */
static int64_t find8(const char *what, const uint8_t *src, int64_t start, int64_t hlen,
                     const uint8_t *nd, int64_t nlen)
{
    uint8_t *s = dup8(src, start + hlen);
    uint8_t *n = dup8(nd, nlen);
    int64_t got = ev_str_find8(s, start, hlen, n, nlen);
    int64_t want = ref8(s, start, hlen, n, nlen);
    EV_CHECK(got == want, "find8 %s: start=%lld hlen=%lld nlen=%lld got %lld want %lld", what,
             (long long)start, (long long)hlen, (long long)nlen, (long long)got, (long long)want);
    free(s);
    free(n);
    return got;
}

static int64_t find32(const char *what, const char32_t *src, int64_t start, int64_t hlen,
                      const char32_t *nd, int64_t nlen)
{
    char32_t *s = dup32(src, start + hlen);
    char32_t *n = dup32(nd, nlen);
    int64_t got = ev_str_find32(s, start, hlen, n, nlen);
    int64_t want = ref32(s, start, hlen, n, nlen);
    EV_CHECK(got == want, "find32 %s: start=%lld hlen=%lld nlen=%lld got %lld want %lld", what,
             (long long)start, (long long)hlen, (long long)nlen, (long long)got, (long long)want);
    free(s);
    free(n);
    return got;
}

static void to32(char32_t *out, const char *s)
{
    while (*s) *out++ = (unsigned char)*s++;
}

#define B(s) ((const uint8_t *)(s))

static void edges(void)
{
    /* find8 */
    EV_CHECK(find8("empty needle", B("abc"), 0, 3, B(""), 0) == 0, "find8 empty needle -> 0");
    EV_CHECK(find8("empty needle, empty view", B(""), 0, 0, B(""), 0) == 0, "find8 empty/empty -> 0");
    EV_CHECK(find8("needle longer", B("abc"), 0, 3, B("abcd"), 4) == -1, "find8 longer needle -> -1");
    EV_CHECK(find8("needle longer than view", B("abcdef"), 2, 2, B("cde"), 3) == -1,
             "find8 needle longer than the VIEW (not the array) -> -1");
    EV_CHECK(find8("at view start", B("hello world"), 0, 11, B("hel"), 3) == 0, "find8 match at start");
    EV_CHECK(find8("at view end", B("hello world"), 0, 11, B("rld"), 3) == 8, "find8 match at end");
    EV_CHECK(find8("no match", B("hello world"), 0, 11, B("xyz"), 3) == -1, "find8 no match");
    EV_CHECK(find8("non-zero start", B("xxabcab"), 2, 5, B("ab"), 2) == 0,
             "find8 index is relative to the view start");
    EV_CHECK(find8("non-zero start, later match", B("abxxxab"), 2, 5, B("ab"), 2) == 3,
             "find8 a match before the view is not seen; the later one is view-relative");
    EV_CHECK(find8("view end excluded", B("xxxxab"), 0, 5, B("ab"), 2) == -1,
             "find8 does not match past hlen");
    EV_CHECK(find8("repeated prefix", B("aaaaaaab"), 0, 8, B("aaaab"), 5) == 3, "find8 aaaab in aaaaaaab");

    /* find32, same shapes */
    char32_t h[32], n[16];
    to32(h, "hello world");
    to32(n, "rld");
    EV_CHECK(find32("at view end", h, 0, 11, n, 3) == 8, "find32 match at end");
    EV_CHECK(find32("at view start", h, 0, 11, h, 3) == 0, "find32 match at start");
    to32(n, "xyz");
    EV_CHECK(find32("no match", h, 0, 11, n, 3) == -1, "find32 no match");
    EV_CHECK(find32("empty needle", h, 0, 11, n, 0) == 0, "find32 empty needle -> 0");
    EV_CHECK(find32("needle longer", h, 0, 2, h, 3) == -1, "find32 longer needle -> -1");
    to32(h, "xxabcab");
    to32(n, "ab");
    EV_CHECK(find32("non-zero start", h, 2, 5, n, 2) == 0, "find32 index is view-relative");
    to32(h, "aaaaaaab");
    to32(n, "aaaab");
    EV_CHECK(find32("repeated prefix", h, 0, 8, n, 5) == 3, "find32 aaaab in aaaaaaab");

    /* Non-Horspool path: a needle holding a code point >= 256. */
    char32_t hu[] = {'a', 0x00E9, 'b', 0x2603, 0x1F600, 'c', 0x2603, 0x00E9, 0x1F600};
    char32_t n1[] = {0x2603, 0x1F600};
    char32_t n2[] = {0x1F600, 'c', 0x2603};
    char32_t n3[] = {0x00E9, 0x2603};
    char32_t n4[] = {0x00E9, 0x1F600};
    EV_CHECK(find32("U+2603 U+1F600", hu, 0, 9, n1, 2) == 3, "find32 non-ASCII needle found at 3");
    EV_CHECK(find32("U+1F600 c U+2603", hu, 0, 9, n2, 3) == 4, "find32 mixed needle found at 4");
    EV_CHECK(find32("U+E9 U+2603 absent", hu, 0, 9, n3, 2) == -1, "find32 U+00E9 U+2603 not adjacent");
    EV_CHECK(find32("U+E9 U+1F600 at end", hu, 0, 9, n4, 2) == 7, "find32 U+00E9 U+1F600 at the view end");
    EV_CHECK(find32("U+E9 alone (Horspool, < 256)", hu, 0, 9, n4, 1) == 1, "find32 U+00E9 alone");

    /* Horspool path in a haystack full of code points >= 256. */
    char32_t hb[] = {0x2603, 0x1F600, 'a', 0x2603, 'a', 'b', 0x10FFFF, 'a', 'b', 'c'};
    char32_t n5[] = {'a', 'b', 'c'};
    char32_t n6[] = {'b', 'a'};
    EV_CHECK(find32("small needle among big code points", hb, 0, 10, n5, 3) == 7,
             "find32 [0,256) needle in a mixed haystack");
    EV_CHECK(find32("small needle absent", hb, 0, 10, n6, 2) == -1, "find32 [0,256) needle absent");
}

static void every_byte(void)
{
    uint8_t hay[256];
    char32_t hay32[256];
    for (int i = 0; i < 256; i++) {
        hay[i] = (uint8_t)(255 - i);          /* each value exactly once, not in index order */
        hay32[i] = (char32_t)(255 - i);
    }
    long bad8 = 0, bad32 = 0;
    for (int v = 0; v < 256; v++) {
        uint8_t nd = (uint8_t)v;
        char32_t nd32 = (char32_t)v;
        if (find8("1-byte needle", hay, 0, 256, &nd, 1) != 255 - v) bad8++;
        if (find32("1-unit needle", hay32, 0, 256, &nd32, 1) != 255 - v) bad32++;
    }
    EV_CHECK(bad8 == 0, "find8: %ld of 256 one-byte needles at the wrong index", bad8);
    EV_CHECK(bad32 == 0, "find32: %ld of 256 one-unit needles at the wrong index", bad32);
}

#define CASES 200000

static void random8(void)
{
    static const int alpha[3] = {2, 4, 256};
    uint8_t src[4 + 64], nd[8];
    for (int c = 0; c < CASES; c++) {
        int k = alpha[c % 3];
        int64_t start = (int64_t)(xorshift64() % 4);
        int64_t hlen = (int64_t)(xorshift64() % 65);
        int64_t nlen = (int64_t)(xorshift64() % 9);
        for (int64_t i = 0; i < start + hlen; i++) {
            uint64_t r = xorshift64() % (uint64_t)k;
            src[i] = (uint8_t)(k == 256 ? r : 'a' + r);
        }
        if (nlen <= hlen && (xorshift64() & 1)) {
            int64_t at = (int64_t)(xorshift64() % (uint64_t)(hlen - nlen + 1));
            memcpy(nd, src + start + at, (size_t)nlen);
        } else {
            for (int64_t i = 0; i < nlen; i++) {
                uint64_t r = xorshift64() % (uint64_t)k;
                nd[i] = (uint8_t)(k == 256 ? r : 'a' + r);
            }
        }
        find8("random", src, start, hlen, nd, nlen);
    }
}

static void random32(void)
{
    char32_t src[4 + 64], nd[8];
    for (int c = 0; c < CASES; c++) {
        char32_t set[3];
        int k;
        switch (c % 3) {
        case 0:  set[0] = 'a'; set[1] = 'b'; k = 2; break;
        case 1:  set[0] = 'a'; set[1] = 0x2603; k = 2; break;
        default:
            for (int i = 0; i < 3; i++) set[i] = (char32_t)(xorshift64() % 0x110000);
            k = 3;
            break;
        }
        int64_t start = (int64_t)(xorshift64() % 4);
        int64_t hlen = (int64_t)(xorshift64() % 65);
        int64_t nlen = (int64_t)(xorshift64() % 9);
        for (int64_t i = 0; i < start + hlen; i++) src[i] = set[xorshift64() % (uint64_t)k];
        if (nlen <= hlen && (xorshift64() & 1)) {
            int64_t at = (int64_t)(xorshift64() % (uint64_t)(hlen - nlen + 1));
            memcpy(nd, src + start + at, (size_t)nlen * sizeof(char32_t));
        } else {
            for (int64_t i = 0; i < nlen; i++) nd[i] = set[xorshift64() % (uint64_t)k];
        }
        find32("random", src, start, hlen, nd, nlen);
    }
}

int main(void)
{
    edges();
    every_byte();
    random8();
    random32();
    return ev_oracle_finish("strfindOracle");
}
