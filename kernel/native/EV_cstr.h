/* EV_cstr.h — C strings in and out of a byte EvArr, and the error report's writer.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * This is where text crosses between Envzn and C: a program's entry point and
 * the marshalling of a String through a FOREIGN call both go through it. Three of
 * the functions have an inline counterpart elsewhere in the kernel that does the
 * same job:
 *
 *   _msg_from_cstr    (EV_status.hpp)   ~ ev_arr_from_cstr
 *   _cstr_from_string (EV_helpers.hpp)  ~ ev_utf32_to_cstr: encode, allocate and
 *                                         terminate in one call, refusing U+0000
 *   _ev_eputs_u32     (EV_helpers.hpp)  ~ ev_write_utf32_as_utf8
 *
 * Transcoding between char8 and char32 belongs to UTFCodec, which is Envzn; these
 * only move bytes, except at the C boundary itself: ev_utf32_to_cstr encodes a
 * String for C in one call, and ev_bytes_to_utf32 / ev_cstr_to_utf32 decode C
 * text for a String in one call, all three through the kernel's own UTF engine
 * (EV_utf_native, EV_utf_simd). Byte
 * arrays are EvArr of element size 1, char32 arrays of element size 4. Out of
 * memory is not a status here: ev_malloc aborts or raises OutOfMemoryError
 * (EV_memory.h).
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. "Out of memory" in a Panics
 * line means EV_memory.h's build-time choice: abort, or OutOfMemoryError.
 */
#ifndef EV_CSTR_H
#define EV_CSTR_H

#include <stdint.h>
#include "EV_arr.h"
#include "EV_utf_native.h"  /* ev_utf_char32_t, ssize_t */

#ifdef __cplusplus
extern "C" {
#endif

#define EV_CSTR_OK            0
#define EV_CSTR_EMBEDDED_NUL  1   /* the array holds a 0x00 a C string cannot carry */
#define EV_CSTR_EXHAUSTED    -1   /* the byte ceiling (EV_ARR_MAX_BYTES) */
#define EV_CSTR_NOT_SCALAR    2   /* a code point UTF-8 cannot encode (never in a String) */

/* The copy is byte-exact: invalid UTF-8 is passed through for UTFCodec to judge.

   Does:    copies C string `s` into a new byte array `*out`.
   When:    C text entering Envzn (a status message, a C function's result).
   Expects: s: a NUL-terminated string, or NULL. out: an EvArr to fill.
   Returns: EV_CSTR_OK, or EV_CSTR_EXHAUSTED. NULL and "" give an empty array.
   Frees:   nothing; *out's old contents are overwritten. Free *out with ev_arr_free.
   Fails:   EV_CSTR_EXHAUSTED past the byte ceiling; `*out` is then empty.
   Panics:  out of memory only. */
int ev_arr_from_cstr(const char *s, EvArr *out);

/* `strlen`, taking the pointer as the untyped handle Envzn holds it as (UNSAFE.HANDLE).

   Does:    the byte length of the C string at `s`.
   When:    TextEncoding.stringFromCString, before copying the bytes into an owned array.
   Expects: s: a NUL-terminated string, or NULL.
   Returns: the length, without the terminator; 0 for NULL.
   Frees:   nothing.
   Fails:   never; an unterminated `s` reads past its end.
   Panics:  never. */
int64_t ev_cstr_len(const void *s);

/* C text to a String's code points, one call each way it arrives: counted bytes, or a C
   string. Both decode through ev_utf8_to_utf32 (EV_utf_native, EV_utf_simd).
   TextEncoding.stringFromBytes / stringFromCString call them, and so does emitted code
   wherever a FOREIGN result, a `main` argument or a status message becomes a String. The
   decode validates (overlong, surrogate, out-of-range, truncated) and applies no further
   rule about which characters a String may hold.

   Does:    decodes the `n` UTF-8 bytes at `p` into `dst`.
   When:    C memory the caller keeps becoming a String (TextEncoding.stringFromBytes).
   Expects: p: `n` readable bytes, or NULL. dst: room for `dstcap` code points; `n` always
            suffices (UTF-8 never has fewer bytes than code points).
   Returns: the number of code points written; 0 for NULL or n <= 0; -1 for bytes that are
            not UTF-8, or a `dstcap` too small.
   Frees:   nothing.
   Fails:   -1 as above; `dst` is then unspecified. The caller makes the empty String.
   Panics:  never. */
ssize_t ev_bytes_to_utf32(const void *p, int64_t n, ev_utf_char32_t *dst, size_t dstcap);

/* ev_bytes_to_utf32 over the C string's bytes, measured by ev_cstr_len.

   Does:    decodes the NUL-terminated UTF-8 at `s` into `dst`.
   When:    a C string becoming a String (TextEncoding.stringFromCString; FOREIGN results,
            `main` arguments and status messages).
   Expects: s: a NUL-terminated string, or NULL. dst: room for `dstcap` code points;
            ev_cstr_len(s) always suffices.
   Returns: the number of code points written; 0 for NULL or ""; -1 for bytes that are not
            UTF-8, or a `dstcap` too small.
   Frees:   nothing; `s` stays the caller's.
   Fails:   -1 as above; `dst` is then unspecified. The caller makes the empty String.
   Panics:  never. */
ssize_t ev_cstr_to_utf32(const void *s, ev_utf_char32_t *dst, size_t dstcap);

/* A C string would silently end at an inner 0x00, so that is refused. (A String reaches C
   through ev_utf32_to_cstr below, which refuses U+0000 the same way.)

   Does:    a NUL-terminated copy of byte array `bytes`, in `*out`.
   When:    Envzn text leaving for C, after UTFCodec encodes it to UTF-8.
   Expects: bytes: a byte array, or NULL. out: where the copy goes.
   Returns: EV_CSTR_OK, or EV_CSTR_EMBEDDED_NUL. Empty or NULL gives "".
   Frees:   nothing. The caller frees *out with ev_free.
   Fails:   EV_CSTR_EMBEDDED_NUL on a 0x00 inside `bytes`; `*out` is then NULL.
   Panics:  out of memory only. */
int ev_arr_to_cstr(const EvArr *bytes, char **out);

/* A String's code points straight to the C string a FOREIGN call passes: encode, allocate
   and terminate in one call. A U+0000 is refused, as ev_arr_to_cstr refuses a 0x00 byte: the
   C string would silently end there (Constitution I.N(h.vi)).

   Does:    the NUL-terminated UTF-8 of char32 array `chars`, in `*out`.
   When:    a String argument crossing to C (a FOREIGN call). Not for a byte array: ev_arr_to_cstr.
   Expects: chars: a char32 array (a String's code points), or NULL. out: where the C string goes.
   Returns: EV_CSTR_OK, EV_CSTR_EMBEDDED_NUL, or EV_CSTR_NOT_SCALAR. Empty or NULL gives "".
   Frees:   nothing. The caller frees *out with ev_free.
   Fails:   on U+0000, or a non-scalar (never in a String); `*out` is then NULL. The caller PANICs
            EncodingError.
   Panics:  out of memory only. */
int ev_utf32_to_cstr(const EvArr *chars, char **out);

/* It allocates nothing: it encodes into a 512-byte stack buffer and flushes as it
   fills, so it can still report an OutOfMemoryError. Byte for byte the output of
   `_ev_eputs_u32`: the same encoding (U+0000 written as a 0x00 byte; no code point
   validated), the same flush boundary. Unlike it, a short write or EINTR is retried.

   Does:    writes char32 array `chars` to `fd` as UTF-8.
   When:    an uncaught error's report; anywhere that must not allocate.
   Expects: fd: an open descriptor. chars: a char32 array, or NULL.
   Returns: nothing. A NULL or empty array writes nothing.
   Frees:   nothing.
   Fails:   silently: a write error other than EINTR is dropped.
   Panics:  never. */
void ev_write_utf32_as_utf8(int fd, const EvArr *chars);

#ifdef __cplusplus
}
#endif

#endif /* EV_CSTR_H */
