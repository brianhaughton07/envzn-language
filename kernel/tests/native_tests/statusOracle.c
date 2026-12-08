/* statusOracle.c — the STATUS block's C writers (EV_status_native.h).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * translate/REQUEST_errno_status.md and REQUEST_status_message.md. Impl-only: the
 * C++ forms (`_STATUS_FAILURE` + `strerror`, `_ev_status_msg`) truncate a message
 * BYTE-wise, where the request asks for a cut on a character boundary, so a ref/impl
 * differential would only report that ruled difference. The layout agreement with
 * C++'s `_EvStatus` is pinned by static_asserts in EV_status.hpp, which every C++
 * kernel build compiles.
 *
 *   ev_status_set_errno       FAILURE, the errno, strerror(errno); errno read first
 *   ev_status_msg_from_chars  whole characters up to 127 bytes, U+FFFD for a
 *                             non-scalar, "" for NULL / empty, always NUL-terminated
 */
#include <errno.h>
#include <stdint.h>
#include <string.h>

#include "EV_status_native.h"
#include "EV_cstructs.h"
#include "ev_oracle.h"

static EvArr chars(const uint32_t *cp, int64_t n) {
    EvArr a;
    memset(&a, 0, sizeof a);
    a.data = (void *)cp;
    a.length = n;
    a.capacity = n;
    a.growAt = n;
    return a;
}

/* The message, written over a buffer of 0xAA so a missing NUL or an overrun shows. */
static void write_msg(char out[EV_STATUS_MSG_CAP], const uint32_t *cp, int64_t n) {
    memset(out, 0xAA, EV_STATUS_MSG_CAP);
    EvArr a = chars(cp, n);
    ev_status_msg_from_chars(out, &a);
}

/* Is `s` valid UTF-8, every sequence complete? */
static int valid_utf8(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        int n = *p < 0x80 ? 1 : (*p >> 5) == 6 ? 2 : (*p >> 4) == 14 ? 3 : (*p >> 3) == 30 ? 4 : 0;
        if (n == 0) {
            return 0;
        }
        for (int k = 1; k < n; ++k) {
            if ((p[k] >> 6) != 2) {
                return 0;
            }
        }
        p += n;
    }
    return 1;
}

static void errno_checks(void) {
    EvStatus st;
    memset(&st, 0xAA, sizeof st);
    errno = ENOENT;
    ev_status_set_errno(&st);
    EV_CHECK(st.kind == EV_STATUS_FAILURE, "kind %d", st.kind);
    EV_CHECK(st.code == ENOENT, "code %d", st.code);
    EV_CHECK(strcmp(st.msg, strerror(ENOENT)) == 0, "msg '%s'", st.msg);
    EV_OBSERVE("errno.ENOENT.msg", "%s", st.msg);

    memset(&st, 0xAA, sizeof st);
    errno = EACCES;
    ev_status_set_errno(&st);
    EV_CHECK(st.code == EACCES && strcmp(st.msg, strerror(EACCES)) == 0, "EACCES: %d '%s'", st.code, st.msg);

    /* an errno strerror has no text for still gives a message, and fits */
    memset(&st, 0xAA, sizeof st);
    errno = 99999;
    ev_status_set_errno(&st);
    EV_CHECK(st.code == 99999, "unknown code %d", st.code);
    EV_CHECK(memchr(st.msg, '\0', EV_STATUS_MSG_CAP) != NULL && st.msg[0] != '\0', "unknown errno msg");

    /* errno 0 is still a FAILURE with code 0: the caller only asks on the sentinel edge */
    memset(&st, 0xAA, sizeof st);
    errno = 0;
    ev_status_set_errno(&st);
    EV_CHECK(st.kind == EV_STATUS_FAILURE && st.code == 0, "errno 0: %d %d", st.kind, st.code);
}

static void message_checks(void) {
    char out[EV_STATUS_MSG_CAP];
    uint32_t cp[200];

    /* plain ASCII, and the empty and NULL forms */
    const uint32_t hi[] = {'o', 'p', 'e', 'n', ' ', 'f', 'a', 'i', 'l', 'e', 'd'};
    write_msg(out, hi, 11);
    EV_CHECK(strcmp(out, "open failed") == 0, "ascii '%s'", out);
    write_msg(out, hi, 0);
    EV_CHECK(out[0] == '\0', "empty array");
    memset(out, 0xAA, sizeof out);
    ev_status_msg_from_chars(out, NULL);
    EV_CHECK(out[0] == '\0', "NULL array");
    EvArr none = chars(NULL, 0);
    memset(out, 0xAA, sizeof out);
    ev_status_msg_from_chars(out, &none);
    EV_CHECK(out[0] == '\0', "no storage");

    /* 127 ASCII fit exactly; 130 are cut to 127 */
    for (int i = 0; i < 200; ++i) {
        cp[i] = 'a' + (uint32_t)(i % 26);
    }
    write_msg(out, cp, 127);
    EV_CHECK(strlen(out) == 127 && out[127] == '\0', "127 ascii: %zu", strlen(out));
    write_msg(out, cp, 130);
    EV_CHECK(strlen(out) == 127 && out[127] == '\0', "130 ascii cut: %zu", strlen(out));

    /* the cut never splits a character: an N-byte character that would end past byte 127
       is left out whole, and one that ends exactly at 127 is kept */
    const struct { uint32_t c; int width; } wide[] = {
        {0x00E9u, 2},      /* é */
        {0x20ACu, 3},      /* € */
        {0x1F600u, 4},     /* 😀 */
    };
    for (int w = 0; w < 3; ++w) {
        int width = wide[w].width;
        int fits = 127 - width;              /* ASCII before it, so it ends at byte 127 */
        for (int i = 0; i < fits; ++i) {
            cp[i] = 'x';
        }
        cp[fits] = wide[w].c;
        write_msg(out, cp, fits + 1);
        EV_CHECK(strlen(out) == 127, "w%d ends at 127: %zu", width, strlen(out));
        cp[0] = 'y';                         /* one more ASCII: now it would end at 128 */
        for (int i = 0; i <= fits; ++i) {
            cp[i + 1] = (i < fits) ? 'x' : wide[w].c;
        }
        cp[0] = 'y';
        write_msg(out, cp, fits + 2);
        EV_CHECK(strlen(out) == (size_t)(fits + 1), "w%d left out whole: %zu", width, strlen(out));
        EV_CHECK(valid_utf8(out), "w%d cut is valid UTF-8", width);
    }

    /* a non-scalar is U+FFFD (EF BF BD) */
    const uint32_t bad[] = {'a', 0xD800u, 'b', 0x110000u, 'c'};
    write_msg(out, bad, 5);
    EV_CHECK(strcmp(out, "a\xEF\xBF\xBD" "b\xEF\xBF\xBD" "c") == 0, "replacement '%s'", out);
    EV_CHECK(valid_utf8(out), "replacement is valid UTF-8");

    /* every width, mixed, encodes exactly */
    const uint32_t mix[] = {'A', 0x00E9u, 0x20ACu, 0x1F600u};
    write_msg(out, mix, 4);
    EV_CHECK(strcmp(out, "A\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80") == 0, "mixed '%s'", out);
    EV_OBSERVE("msg.mixed.len", "%zu", strlen(out));

    /* a long message of 4-byte characters: 31 fit (124 bytes), the 32nd would reach 128 */
    for (int i = 0; i < 40; ++i) {
        cp[i] = 0x1F600u;
    }
    write_msg(out, cp, 40);
    EV_CHECK(strlen(out) == 124 && valid_utf8(out), "31 emoji: %zu", strlen(out));
}

int main(void) {
    errno_checks();
    message_checks();
    return ev_oracle_finish("statusOracle");
}
