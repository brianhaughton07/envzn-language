/* EV_snap.h — the SNAPSHOT line formatters, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * One function per kind of value. Each formats one line and writes it to fd 2 with dprintf
 * (unbuffered, so nothing is lost when an ASSERT aborts right after). The compiler turns a SNAPSHOT
 * (and the dump an ASSERT / UNREACHABLE! prints) into calls to the kernel's `DebugDump` namespace,
 * whose FOREIGN BINDs are these. Only code built with `-debug` runs them.
 *
 * Every value line is `<pad><type> <name> = <value>\n`.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_SNAP_H
#define EV_SNAP_H

#include <stdbool.h>
#include <stdint.h>

/* `UNION NumStore` (Number.ev) is defined once, as C, in the emitted EV_cstructs.h; this header only
   names it, as EV_arr.h names EvArr — so it parses on its own (the C catalog reads it with
   -I native and nothing else). EV_snap.c includes EV_cstructs.h for the arms and NumberKind's
   values. */
typedef union _EV_ENVZN_NumStore _EV_ENVZN_NumStore;

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    writes `SNAPSHOT at <at>`, the snapshot's first line.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: at: `<src>:<line>[ in LABEL a > b]`, NUL-terminated.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_header(const char *at);

/* Does:    writes one fixed line: `@T[]`, `@Class`, `{`, `}` or `(empty)`.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: line: the text, NUL-terminated.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_line(const char *line);

/* Does:    writes a collection's count: `<header> (<n> <unit>)`.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: header, unit: NUL-terminated. n: the count.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_count(const char *header, int64_t n, const char *unit);

/* Does:    writes `<pad><type> <name> = <v>`, a signed integer in decimal.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_i64(const char *pad, const char *type, const char *name, int64_t v);           /* %lld */

/* Does:    writes `<pad><type> <name> = <v>`, an unsigned integer in decimal.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_u64(const char *pad, const char *type, const char *name, uint64_t v);          /* %llu */

/* Does:    writes `<pad><type> <name> = <v>`, a signed 128-bit integer in decimal.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_i128(const char *pad, const char *type, const char *name, __int128 v);         /* decimal */

/* Does:    writes `<pad><type> <name> = <v>`, an unsigned 128-bit integer in decimal.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_u128(const char *pad, const char *type, const char *name, unsigned __int128 v);

/* Does:    writes `<pad><type> <name> = <v>`, a float at 17 significant digits.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_f64(const char *pad, const char *type, const char *name, double v);            /* %.17g */

/* Does:    writes `<pad><type> <name> = true` or `= false`.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. v: the value.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_bool(const char *pad, const char *type, const char *name, bool v);             /* true/false */

/* Does:    writes `<pad><type> <name> = U+XXXX`, a code point in hex.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. cp: the code point.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_cp(const char *pad, const char *type, const char *name, uint32_t cp);          /* U+%04X */

/* Does:    writes `<pad><type> <name> = <utf8>`; in quotes when `quoted`.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. utf8: the text, or NULL (printed as
            empty). quoted: a String's.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_text(const char *pad, const char *type, const char *name, const char *utf8, bool quoted);

/* Does:    writes `<pad><type> <name> = <v>`, a `number` read by its NumberKind tag.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. tag: its NumberKind. store: its NumStore.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_number(const char *pad, const char *type, const char *name, int32_t tag,
                    const _EV_ENVZN_NumStore *store);

/* Does:    writes `<pad><type> <name> = <re> + <im>im`, each part a `number`.
   When:    a SNAPSHOT (and an ASSERT's dump) in a -debug build.
   Expects: pad, type, name: the line's indent and labels. re_tag, re, im_tag, im: each part's tag
            and store.
   Returns: nothing; one line on stderr (fd 2), unbuffered.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_snap_complex(const char *pad, const char *type, const char *name, int32_t re_tag,
                     const _EV_ENVZN_NumStore *re, int32_t im_tag, const _EV_ENVZN_NumStore *im);

#ifdef __cplusplus
}
#endif

#endif /* EV_SNAP_H */
