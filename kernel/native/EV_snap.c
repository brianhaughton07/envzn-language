/* EV_snap.c — the SNAPSHOT line formatters. Contract in EV_snap.h.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_snap.h"
#include "EV_cstructs.h"   /* NumStore's arms and NumberKind's values, emitted from Number.ev / enums.ev */

#include <stdio.h>

/* The contract is in EV_snap.h. */
void ev_snap_header(const char *at) { dprintf(2, "SNAPSHOT at %s\n", at); }

/* The contract is in EV_snap.h. */
void ev_snap_line(const char *line) { dprintf(2, "%s\n", line); }

/* The contract is in EV_snap.h. */
void ev_snap_count(const char *header, int64_t n, const char *unit)
{
    dprintf(2, "%s (%lld %s)\n", header, (long long)n, unit);
}

/* The contract is in EV_snap.h. */
void ev_snap_i64(const char *pad, const char *type, const char *name, int64_t v)
{
    dprintf(2, "%s%s %s = %lld\n", pad, type, name, (long long)v);
}

/* The contract is in EV_snap.h. */
void ev_snap_u64(const char *pad, const char *type, const char *name, uint64_t v)
{
    dprintf(2, "%s%s %s = %llu\n", pad, type, name, (unsigned long long)v);
}

/* printf has no 128-bit conversion: the digits are built from the low end. 39 digits hold
   2^128 - 1; one more for a sign.

Does:    writes `v` in decimal, backwards from `end`, NUL-terminated.
   When:    the two 128-bit formatters.
   Expects: v: the value. end: one past the last byte of a buffer of at least 40 bytes.
   Returns: the first digit, inside the caller's buffer.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static const char *ev_snap__u128_digits(unsigned __int128 v, char *end)
{
    char *p = end;
    *--p = '\0';
    do {
        *--p = (char)('0' + (int)(v % 10));
        v /= 10;
    } while (v != 0);
    return p;
}

/* The contract is in EV_snap.h. */
void ev_snap_u128(const char *pad, const char *type, const char *name, unsigned __int128 v)
{
    char buf[48];
    dprintf(2, "%s%s %s = %s\n", pad, type, name, ev_snap__u128_digits(v, buf + sizeof buf));
}

/* The contract is in EV_snap.h. */
void ev_snap_i128(const char *pad, const char *type, const char *name, __int128 v)
{
    char buf[48];
    /* The magnitude as unsigned: -(INT128_MIN) does not fit __int128, but 0 - (unsigned)v is exact. */
    unsigned __int128 mag = v < 0 ? (unsigned __int128)0 - (unsigned __int128)v : (unsigned __int128)v;
    dprintf(2, "%s%s %s = %s%s\n", pad, type, name, v < 0 ? "-" : "",
            ev_snap__u128_digits(mag, buf + sizeof buf));
}

/* The contract is in EV_snap.h. */
void ev_snap_f64(const char *pad, const char *type, const char *name, double v)
{
    dprintf(2, "%s%s %s = %.17g\n", pad, type, name, v);
}

/* The contract is in EV_snap.h. */
void ev_snap_bool(const char *pad, const char *type, const char *name, bool v)
{
    dprintf(2, "%s%s %s = %s\n", pad, type, name, v ? "true" : "false");
}

/* The contract is in EV_snap.h. */
void ev_snap_cp(const char *pad, const char *type, const char *name, uint32_t cp)
{
    dprintf(2, "%s%s %s = U+%04X\n", pad, type, name, (unsigned)cp);
}

/* The contract is in EV_snap.h. */
void ev_snap_text(const char *pad, const char *type, const char *name, const char *utf8, bool quoted)
{
    const char *q = quoted ? "\"" : "";
    dprintf(2, "%s%s %s = %s%s%s\n", pad, type, name, q, utf8 != NULL ? utf8 : "", q);
}

/* One `number`'s value into `buf`, by its own tag.

Does:    formats a `number` as text, reading the arm its tag names.
   When:    ev_snap_number, and each part of ev_snap_complex.
   Expects: buf, cap: the output buffer and its size. tag: a NumberKind. s: the store.
   Returns: nothing; `buf` holds the NUL-terminated text.
   Frees:   nothing.
   Fails:   never; an unknown tag is shown as `<number tag N>`.
   Panics:  never. */
static void ev_snap__number(char *buf, size_t cap, int32_t tag, const _EV_ENVZN_NumStore *s)
{
    switch (tag) {
    case _EV_ENVZN_NumberKind_INTEGER:
        snprintf(buf, cap, "%lld", (long long)s->i);
        break;
    case _EV_ENVZN_NumberKind_UNSIGNED:
        snprintf(buf, cap, "%llu", (unsigned long long)s->u);
        break;
    case _EV_ENVZN_NumberKind_FLOAT:
        snprintf(buf, cap, "%.17g", s->f);
        break;
    default:
        snprintf(buf, cap, "<number tag %d>", (int)tag);   /* not a NumberKind: shown, never guessed */
        break;
    }
}

/* The contract is in EV_snap.h. */
void ev_snap_number(const char *pad, const char *type, const char *name, int32_t tag,
                    const _EV_ENVZN_NumStore *store)
{
    char v[64];
    ev_snap__number(v, sizeof v, tag, store);
    dprintf(2, "%s%s %s = %s\n", pad, type, name, v);
}

/* The contract is in EV_snap.h. */
void ev_snap_complex(const char *pad, const char *type, const char *name, int32_t re_tag,
                     const _EV_ENVZN_NumStore *re, int32_t im_tag, const _EV_ENVZN_NumStore *im)
{
    char r[64], i[64];
    ev_snap__number(r, sizeof r, re_tag, re);
    ev_snap__number(i, sizeof i, im_tag, im);
    dprintf(2, "%s%s %s = %s + %sim\n", pad, type, name, r, i);
}
