/* EV_cstr.c — C strings in and out of a byte EvArr, and the error report's writer.
 * Contracts in EV_cstr.h.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_cstr.h"
#include "EV_cstructs.h"   /* EvArr's fields */
#include "EV_memory.h"
#include "EV_utf_native.h"  /* ev_bytes_to_utf32 decodes through the window layer */
#include "EV_utf_simd.h"    /* ev_utf32_to_cstr measures and encodes through the engine */

#include <errno.h>
#include <string.h>
#include <unistd.h>

/* The contract is in EV_cstr.h. */
int ev_arr_from_cstr(const char *s, EvArr *out)
{
    memset(out, 0, sizeof *out);
    if (s == NULL) {
        return EV_CSTR_OK;
    }
    const size_t n = strlen(s);
    if (n == 0) {
        return EV_CSTR_OK;
    }
    if ((uint64_t)n > (uint64_t)EV_ARR_MAX_BYTES) {
        return EV_CSTR_EXHAUSTED;
    }
    /* The stated size first, so the copy below lands in one allocation; then the
       bulk append, which owns `length`: this file never writes that field. */
    if (ev_arr_reserve_exact(out, (int64_t)n, 1, 1) < 0) {
        return EV_CSTR_EXHAUSTED;
    }
    const EvArr view = {(void *)s, (int64_t)n, (int64_t)n, (int64_t)n};
    if (ev_arr_append_range_bytes(out, &view, 1, 1) < 0) {
        ev_arr_free(out);
        return EV_CSTR_EXHAUSTED;
    }
    return EV_CSTR_OK;
}

/* The contract is in EV_cstr.h. */
int64_t ev_cstr_len(const void *s)
{
    return s == NULL ? 0 : (int64_t)strlen((const char *)s);
}

/* The contract is in EV_cstr.h. */
ssize_t ev_bytes_to_utf32(const void *p, int64_t n, ev_utf_char32_t *dst, size_t dstcap)
{
    if (p == NULL || n <= 0) {
        return 0;
    }
    return ev_utf8_to_utf32((const uint8_t *)p, (size_t)n, 0, n, dst, dstcap);
}

/* The contract is in EV_cstr.h. */
ssize_t ev_cstr_to_utf32(const void *s, ev_utf_char32_t *dst, size_t dstcap)
{
    return ev_bytes_to_utf32(s, ev_cstr_len(s), dst, dstcap);
}

/* The contract is in EV_cstr.h. */
int ev_arr_to_cstr(const EvArr *bytes, char **out)
{
    const int64_t n = (bytes != NULL && bytes->data != NULL) ? bytes->length : 0;
    if (n > 0 && memchr(bytes->data, 0, (size_t)n) != NULL) {
        *out = NULL;
        return EV_CSTR_EMBEDDED_NUL;
    }
    char *p = (char *)ev_malloc((size_t)n + 1, 1);
    if (n > 0) {
        memcpy(p, bytes->data, (size_t)n);
    }
    p[n] = '\0';
    *out = p;
    return EV_CSTR_OK;
}

/* The contract is in EV_cstr.h. */
int ev_utf32_to_cstr(const EvArr *chars, char **out)
{
    const int64_t n = (chars != NULL && chars->data != NULL) ? chars->length : 0;
    const ev_utf_char32_t *cp = (const ev_utf_char32_t *)(n > 0 ? chars->data : NULL);
    for (int64_t i = 0; i < n; ++i) {
        if (cp[i] == 0) {
            *out = NULL;
            return EV_CSTR_EMBEDDED_NUL;
        }
    }
    /* One measuring pass that also says whether every code point is ASCII: if so, the
       encode is a narrowing copy instead of a per-character encode. */
    int ascii = 1;
    const int64_t bn = n > 0 ? ev_utf_simd_utf8_length_ascii((const uint32_t *)cp, (size_t)n, &ascii) : 0;
    char *p = (char *)ev_malloc((size_t)bn + 1, 1);
    const int64_t got = bn == 0 ? 0
        : ascii ? ev_utf_simd_narrow_ascii((const uint32_t *)cp, (size_t)n, (uint8_t *)p, (size_t)bn)
                : ev_utf_simd_encode((const uint32_t *)cp, (size_t)n, (uint8_t *)p, (size_t)bn);
    if (got != bn) {
        ev_free(p);
        *out = NULL;
        return EV_CSTR_NOT_SCALAR;
    }
    p[bn] = '\0';
    *out = p;
    return EV_CSTR_OK;
}

/* write(2) all of it: a pipe or a terminal may take less than asked, and a signal
   may interrupt. Any other error is dropped, as `_ev_eputs_u32` drops it: there is
   nowhere left to report a failure to report.

   Does:    writes all `n` bytes at `p` to `fd`, retrying short writes and EINTR.
   When:    each flush of ev_write_utf32_as_utf8's buffer.
   Expects: fd: an open descriptor. p, n: the bytes.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently: it stops at the first write error other than EINTR.
   Panics:  never. */
static void ev_cstr__write_all(int fd, const char *p, size_t n)
{
    while (n > 0) {
        const ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        p += w;
        n -= (size_t)w;
    }
}

/* The contract is in EV_cstr.h. */
void ev_write_utf32_as_utf8(int fd, const EvArr *chars)
{
    if (chars == NULL || chars->data == NULL || chars->length <= 0) {
        return;
    }
    const uint32_t *s = (const uint32_t *)chars->data;
    char buf[512];
    size_t off = 0;
    for (int64_t i = 0; i < chars->length; ++i) {
        /* The encoding of `_ev_eputs_u32`, branch for branch, so the bytes agree for
           every input, including a surrogate or a value past U+10FFFF, which it
           encodes as though valid. Validation belongs to UTFCodec, not here. */
        const uint32_t c = s[i];
        unsigned char t[4];
        int k = 0;
        if (c < 0x80u) {
            t[k++] = (unsigned char)c;
        } else if (c < 0x800u) {
            t[k++] = (unsigned char)(0xC0u | (c >> 6));
            t[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        } else if (c < 0x10000u) {
            t[k++] = (unsigned char)(0xE0u | (c >> 12));
            t[k++] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
            t[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        } else {
            t[k++] = (unsigned char)(0xF0u | (c >> 18));
            t[k++] = (unsigned char)(0x80u | ((c >> 12) & 0x3Fu));
            t[k++] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
            t[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        }
        for (int j = 0; j < k; ++j) {
            if (off == sizeof buf) {
                ev_cstr__write_all(fd, buf, sizeof buf);
                off = 0;
            }
            buf[off++] = (char)t[j];
        }
    }
    if (off > 0) {
        ev_cstr__write_all(fd, buf, off);
    }
}
