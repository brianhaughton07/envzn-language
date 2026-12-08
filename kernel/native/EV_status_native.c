/* EV_status_native.c — the STATUS block's two C writers (EV_status_native.h).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "EV_status_native.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted */

_Static_assert(sizeof(EvStatus) == 136, "EvStatus is { i32, i32, [128 x i8] }");
_Static_assert(_Alignof(EvStatus) == 4, "EvStatus aligns as its int32 fields");

/* Copy the NUL-terminated `s` into `msg`, at most 127 bytes, then a NUL. strerror's text
   is ASCII on every platform we build for, so a byte cut is a character cut here.

Does:    copies `s` into the status message, cut to fit.
   When:    ev_status_set_errno.
   Expects: msg: the 128-byte message field. s: the text, or NULL (an empty message).
   Returns: nothing.
   Frees:   nothing.
   Fails:   never; a long text is cut.
   Panics:  never. */
static void copy_message(char msg[EV_STATUS_MSG_CAP], const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n > EV_STATUS_MSG_CAP - 1) {
        n = EV_STATUS_MSG_CAP - 1;
    }
    if (n) {
        memcpy(msg, s, n);
    }
    msg[n] = '\0';
}

/* The contract is in EV_status_native.h. */
void ev_status_set_errno(EvStatus *st) {
    int e = errno;                       /* read first: nothing below may change the report */
    st->kind = EV_STATUS_FAILURE;
    st->code = e;
    const char *text = strerror(e);
    if (text == NULL || text[0] == '\0') {
        char buf[32];
        snprintf(buf, sizeof buf, "errno %d", e);
        copy_message(st->msg, buf);
        return;
    }
    copy_message(st->msg, text);
}

/* The UTF-8 encoding of scalar `c` into `out`; returns its length (1-4). A surrogate or a
   value past U+10FFFF is U+FFFD.

Does:    encodes one code point as UTF-8.
   When:    ev_status_msg_from_chars, once per character.
   Expects: c: the code point. out: four bytes of room.
   Returns: the bytes written, 1 to 4.
   Frees:   nothing.
   Fails:   never; an invalid code point is written as U+FFFD.
   Panics:  never. */
static int encode(uint32_t c, unsigned char out[4]) {
    if (c > 0x10FFFFu || (c >= 0xD800u && c <= 0xDFFFu)) {
        c = 0xFFFDu;
    }
    if (c < 0x80u) {
        out[0] = (unsigned char)c;
        return 1;
    }
    if (c < 0x800u) {
        out[0] = (unsigned char)(0xC0u | (c >> 6));
        out[1] = (unsigned char)(0x80u | (c & 0x3Fu));
        return 2;
    }
    if (c < 0x10000u) {
        out[0] = (unsigned char)(0xE0u | (c >> 12));
        out[1] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
        out[2] = (unsigned char)(0x80u | (c & 0x3Fu));
        return 3;
    }
    out[0] = (unsigned char)(0xF0u | (c >> 18));
    out[1] = (unsigned char)(0x80u | ((c >> 12) & 0x3Fu));
    out[2] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
    out[3] = (unsigned char)(0x80u | (c & 0x3Fu));
    return 4;
}

/* The contract is in EV_status_native.h. */
void ev_status_msg_from_chars(char msg[EV_STATUS_MSG_CAP], const EvArr *chars) {
    size_t at = 0;
    if (chars != NULL && chars->data != NULL) {
        const uint32_t *cp = (const uint32_t *)chars->data;
        for (int64_t i = 0; i < chars->length; ++i) {
            unsigned char b[4];
            int n = encode(cp[i], b);
            if (at + (size_t)n > EV_STATUS_MSG_CAP - 1) {
                break;                   /* the next character does not fit whole: stop */
            }
            memcpy(msg + at, b, (size_t)n);
            at += (size_t)n;
        }
    }
    msg[at] = '\0';
}
