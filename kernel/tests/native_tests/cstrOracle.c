/* cstrOracle.c — C strings in and out of a byte EvArr (EV_cstr.h).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Born a dual-mode oracle (kernel-c-exit-plan.md Phase 5a): `ref` linked
 * ref_cstr.cpp, the C++ `_msg_from_cstr` / `_cstr_from_string` behind the same names,
 * and native_suite.py diffed the two observation logs. The C++ helpers were retired
 * on 2026-11-04 (the native-array switch), so EV_cstr.c is the one implementation
 * and the row is impl-only (2026-11-11); the ref side left with them.
 *
 * What the C++ `main` and FOREIGN text arguments depend on:
 *   - argv bytes arrive BYTE-EXACT, invalid UTF-8 included, so UTFCodec is the one
 *     place that judges them;
 *   - a String's bytes leave as a C string a callee can read to its NUL;
 *   - NULL and "" are an empty array, and an empty array is "".
 *
 * A 0x00 inside the array (plan ruling 2026-10-20): the C function returns
 * EV_CSTR_EMBEDDED_NUL and no string, where the C++ silently ended the C string there.
 *
 * `to_cstr` is checked on VALID UTF-8 only, as it was while the ref side reached the
 * C string through a String (which UTFCodec would repair). Byte-exactness of invalid
 * input is a `from_cstr` property and is checked there.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "EV_cstr.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted (6a′) */
#include "EV_memory.h"
#include "ev_oracle.h"

static uint64_t fnv(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ULL; }
    return h;
}

/* ev_arr_from_cstr(s): status 0, length strlen(s), the same bytes. */
static void from_case(const char *key, const char *s) {
    EvArr a;
    memset(&a, 0xA5, sizeof a);   /* garbage in: the call must overwrite it */
    int st = ev_arr_from_cstr(s, &a);
    size_t n = s != NULL ? strlen(s) : 0;
    EV_CHECK(st == EV_CSTR_OK, "%s: from status %d", key, st);
    EV_CHECK(a.length == (int64_t)n, "%s: length %lld, want %zu", key, (long long)a.length, n);
    EV_CHECK(n == 0 || (a.data != NULL && memcmp(a.data, s, n) == 0), "%s: bytes differ", key);
    EV_CHECK(a.capacity >= a.length, "%s: capacity %lld < length", key, (long long)a.capacity);
    char k[96];
    snprintf(k, sizeof k, "from.%s.len", key);
    EV_OBSERVE(k, "%lld", (long long)a.length);
    snprintf(k, sizeof k, "from.%s.fnv", key);
    EV_OBSERVE(k, "%016llx", (unsigned long long)(a.length ? fnv(a.data, (size_t)a.length) : 0));
    ev_arr_free(&a);
}

/* from then to: the identity, for valid UTF-8. */
static void round_case(const char *key, const char *s) {
    EvArr a;
    char *c = NULL;
    EV_CHECK(ev_arr_from_cstr(s, &a) == EV_CSTR_OK, "%s: from", key);
    int st = ev_arr_to_cstr(&a, &c);
    EV_CHECK(st == EV_CSTR_OK, "%s: to status %d", key, st);
    EV_CHECK(c != NULL && strcmp(c, s != NULL ? s : "") == 0, "%s: round trip differs", key);
    char k[96];
    snprintf(k, sizeof k, "round.%s", key);
    EV_OBSERVE(k, "%d %zu %016llx", st, c ? strlen(c) : (size_t)0,
               (unsigned long long)(c ? fnv(c, strlen(c)) : 0));
    ev_free(c);
    ev_arr_free(&a);
}

int main(void) {
    /* ── ev_arr_from_cstr ─────────────────────────────────────────────── */
    from_case("null", NULL);
    from_case("empty", "");
    from_case("a", "a");
    from_case("ascii", "the quick brown fox jumps over the lazy dog 0123456789 !@#$%^&*()");
    from_case("e-acute", "\xC3\xA9");                 /* U+00E9, 2 bytes */
    from_case("euro", "\xE2\x82\xAC");                /* U+20AC, 3 bytes */
    from_case("emoji", "\xF0\x9F\x98\x80");           /* U+1F600, 4 bytes */
    from_case("mixed", "a\xC3\xA9" "b\xE2\x82\xAC" "c\xF0\x9F\x98\x80" "d");
    from_case("invalid-ff", "\xFF");                  /* never valid in UTF-8 */
    from_case("invalid-lone-cont", "x\x80y");         /* a continuation byte alone */
    from_case("invalid-overlong", "\xC0\xAF");        /* overlong '/' */
    from_case("invalid-surrogate", "\xED\xA0\x80");   /* U+D800 encoded */
    from_case("invalid-truncated", "\xE2\x82");       /* a 3-byte sequence cut short */
    from_case("high-bytes", "\x01\x7F\x80\xBF\xC0\xF5\xFE\xFF");

    /* ev_cstr_len: strlen through an untyped pointer; NULL is 0 */
    EV_CHECK(ev_cstr_len(NULL) == 0, "len: null is 0");
    EV_CHECK(ev_cstr_len("") == 0, "len: empty is 0");
    EV_CHECK(ev_cstr_len("\xF0\x9F\x98\x80" "d") == 5, "len: counts bytes, not code points");

    /* empty input leaves no storage behind */
    {
        EvArr a;
        EV_CHECK(ev_arr_from_cstr("", &a) == EV_CSTR_OK && a.data == NULL && a.capacity == 0,
                 "empty: no storage");
        EV_CHECK(ev_arr_from_cstr(NULL, &a) == EV_CSTR_OK && a.data == NULL && a.capacity == 0,
                 "null: no storage");
    }

    /* 1 MiB, every byte value except 0 */
    {
        const size_t n = (size_t)1 << 20;
        char *big = (char *)malloc(n + 1);
        for (size_t i = 0; i < n; ++i) { big[i] = (char)(1 + (i % 255)); }
        big[n] = '\0';
        from_case("1mib", big);
        free(big);
    }

    /* ── round trip, valid UTF-8 ──────────────────────────────────────── */
    round_case("empty", "");
    round_case("ascii", "hello, world");
    round_case("mixed", "a\xC3\xA9" "b\xE2\x82\xAC" "c\xF0\x9F\x98\x80" "d");
    {
        const size_t n = (size_t)1 << 20;
        char *big = (char *)malloc(n + 1);
        for (size_t i = 0; i < n; ++i) { big[i] = (char)('a' + (i % 26)); }
        big[n] = '\0';
        round_case("1mib", big);
        free(big);
    }

    /* ── ev_arr_to_cstr on a hand-built array ─────────────────────────── */
    {
        EvArr empty;
        memset(&empty, 0, sizeof empty);
        char *c = (char *)1;
        int st = ev_arr_to_cstr(&empty, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "to: empty array -> \"\"");
        EV_OBSERVE("to.empty", "%d %zu", st, c ? strlen(c) : (size_t)99);
        ev_free(c);
    }
    {
        uint8_t bytes[] = {'a', 0x00, 'b'};
        EvArr a = {bytes, 3, 3, 3};
        char *c = (char *)1;
        int st = ev_arr_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_EMBEDDED_NUL && c == NULL,
                 "to: embedded NUL returns EV_CSTR_EMBEDDED_NUL and no string (got %d)", st);
        EV_OBSERVE("to.embedded_nul", "%d %s", st, c ? c : "(null)");
        if (c != NULL && c != (char *)1) { ev_free(c); }
    }
    {
        uint8_t bytes[] = {'x', 'y', 0x00};
        EvArr a = {bytes, 3, 3, 3};
        char *c = (char *)1;
        int st = ev_arr_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_EMBEDDED_NUL && c == NULL, "to: a trailing 0x00 is still inside the array");
        EV_OBSERVE("to.trailing_nul", "%d %s", st, c ? c : "(null)");
        if (c != NULL && c != (char *)1) { ev_free(c); }
    }
    {
        /* the array's length bounds the copy: bytes past it are not read */
        uint8_t bytes[] = {'o', 'k', '!', '!'};
        EvArr a = {bytes, 2, 4, 4};
        char *c = NULL;
        int st = ev_arr_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && strcmp(c, "ok") == 0, "to: length bounds the copy");
        EV_OBSERVE("to.length_bound", "%d %s", st, c ? c : "(null)");
        ev_free(c);
    }
    {
        /* a NULL array is an empty one: "" — never a dereference of the NULL */
        char *c = (char *)1;
        int st = ev_arr_to_cstr(NULL, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "to: NULL array -> \"\"");
        EV_OBSERVE("to.null_array", "%d %zu", st, c ? strlen(c) : (size_t)99);
        ev_free(c);
    }
    {
        /* no storage is an empty array whatever `length` claims: the bytes are
           never read through a NULL `data` */
        EvArr a = {NULL, 5, 5, 5};
        char *c = (char *)1;
        int st = ev_arr_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "to: NULL data with length 5 -> \"\"");
        EV_OBSERVE("to.null_data", "%d %zu", st, c ? strlen(c) : (size_t)99);
        ev_free(c);
    }

    /* ── ev_utf32_to_cstr: a String's code points straight to a C string ─ */
    {
        uint32_t cps[] = {'h', 'i'};
        EvArr a = {cps, 2, 2, 2};
        char *c = (char *)1;
        int st = ev_utf32_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && strcmp(c, "hi") == 0, "utf32: ASCII -> \"hi\"");
        EV_OBSERVE("utf32.ascii", "%d %s", st, c ? c : "(null)");
        ev_free(c);
    }
    {
        /* é (2 bytes), → (3 bytes), 😀 (4 bytes): the encode, and the length it sized */
        uint32_t cps[] = {0xE9, 0x2192, 0x1F600};
        EvArr a = {cps, 3, 3, 3};
        char *c = NULL;
        int st = ev_utf32_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && strcmp(c, "\xC3\xA9\xE2\x86\x92\xF0\x9F\x98\x80") == 0,
                 "utf32: multi-byte code points encode as UTF-8");
        EV_OBSERVE("utf32.multibyte", "%d %zu", st, c ? strlen(c) : (size_t)99);
        ev_free(c);
    }
    {
        EvArr empty;
        memset(&empty, 0, sizeof empty);
        char *c = (char *)1;
        int st = ev_utf32_to_cstr(&empty, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "utf32: empty array -> \"\"");
        ev_free(c);
        c = (char *)1;
        st = ev_utf32_to_cstr(NULL, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "utf32: NULL array -> \"\"");
        ev_free(c);
        EvArr nodata = {NULL, 5, 5, 5};
        c = (char *)1;
        st = ev_utf32_to_cstr(&nodata, &c);
        EV_CHECK(st == EV_CSTR_OK && c != NULL && c[0] == '\0', "utf32: NULL data with length 5 -> \"\"");
        ev_free(c);
    }
    {
        /* U+0000 anywhere inside is refused: a C string would end there */
        uint32_t inner[] = {'a', 0, 'b'};
        uint32_t trailing[] = {'x', 'y', 0};
        EvArr a = {inner, 3, 3, 3};
        EvArr b = {trailing, 3, 3, 3};
        char *c = (char *)1;
        int st = ev_utf32_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_EMBEDDED_NUL && c == NULL, "utf32: inner U+0000 -> EV_CSTR_EMBEDDED_NUL, no string (got %d)", st);
        EV_OBSERVE("utf32.inner_nul", "%d %s", st, c ? c : "(null)");
        c = (char *)1;
        st = ev_utf32_to_cstr(&b, &c);
        EV_CHECK(st == EV_CSTR_EMBEDDED_NUL && c == NULL, "utf32: trailing U+0000 is still inside the array");
    }
    {
        /* a surrogate is not a scalar (never in a String): refused, nothing leaked */
        uint32_t cps[] = {'a', 0xD800};
        EvArr a = {cps, 2, 2, 2};
        char *c = (char *)1;
        int st = ev_utf32_to_cstr(&a, &c);
        EV_CHECK(st == EV_CSTR_NOT_SCALAR && c == NULL, "utf32: a surrogate -> EV_CSTR_NOT_SCALAR, no string (got %d)", st);
        EV_OBSERVE("utf32.not_scalar", "%d %s", st, c ? c : "(null)");
    }

    /* ── ev_cstr_to_utf32 / ev_bytes_to_utf32: C text to a String's code points ─ */
    {
        /* ASCII and every UTF-8 width: é (2), → (3), 😀 (4) */
        const char *s = "a\xC3\xA9\xE2\x86\x92\xF0\x9F\x98\x80";
        uint32_t cps[16] = {0};
        ssize_t got = ev_cstr_to_utf32(s, cps, (size_t)ev_cstr_len(s));
        EV_CHECK(got == 4 && cps[0] == 'a' && cps[1] == 0xE9 && cps[2] == 0x2192 && cps[3] == 0x1F600,
                 "decode: a C string of every width -> 4 code points (got %zd)", got);
        EV_OBSERVE("decode.widths", "%zd %x %x %x %x", got, cps[0], cps[1], cps[2], cps[3]);
    }
    {
        /* NULL and "" are both nothing to decode; dst is not touched */
        uint32_t cps[2] = {7, 7};
        EV_CHECK(ev_cstr_to_utf32(NULL, cps, 2) == 0 && cps[0] == 7, "decode: NULL -> 0, dst untouched");
        EV_CHECK(ev_cstr_to_utf32("", cps, 2) == 0 && cps[0] == 7, "decode: \"\" -> 0, dst untouched");
        EV_CHECK(ev_bytes_to_utf32(NULL, 5, cps, 2) == 0, "decode: NULL bytes with a count -> 0");
        EV_CHECK(ev_bytes_to_utf32("ab", -1, cps, 2) == 0, "decode: a negative count -> 0");
    }
    {
        /* counted bytes: the count bounds the read, an inner 0x00 is a code point like any other */
        const char bytes[] = {'h', 0, 'i', 'X'};
        uint32_t cps[4] = {0};
        ssize_t got = ev_bytes_to_utf32(bytes, 3, cps, 3);
        EV_CHECK(got == 3 && cps[0] == 'h' && cps[1] == 0 && cps[2] == 'i', "decode: counted bytes keep a 0x00 (got %zd)", got);
        EV_OBSERVE("decode.counted", "%zd", got);
    }
    {
        /* not UTF-8 -> -1: a lone continuation byte, an overlong '/', a truncated 3-byte lead */
        uint32_t cps[4] = {0};
        EV_CHECK(ev_cstr_to_utf32("a\x80", cps, 4) == -1, "decode: a lone continuation byte -> -1");
        EV_CHECK(ev_cstr_to_utf32("\xC0\xAF", cps, 4) == -1, "decode: an overlong encoding -> -1");
        EV_CHECK(ev_cstr_to_utf32("\xE2\x86", cps, 4) == -1, "decode: a truncated sequence -> -1");
        EV_CHECK(ev_cstr_to_utf32("\xED\xA0\x80", cps, 4) == -1, "decode: an encoded surrogate -> -1");
        EV_OBSERVE("decode.invalid", "%zd", ev_cstr_to_utf32("a\x80", cps, 4));
    }
    {
        /* a dst too small for the bytes is refused, never overrun */
        uint32_t cps[2] = {0};
        EV_CHECK(ev_cstr_to_utf32("abc", cps, 2) == -1, "decode: dstcap below the byte count -> -1");
    }

    return ev_oracle_finish("cstrOracle");
}
