// EV_strfind_native.c — scalar substring-search accelerator (see
// EV_strfind_native.hpp). Written as C. It depends on <string.h> (memcmp) only.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Correctness note: the 256-entry Horspool skip table is used for ev_str_find32
// only when every needle code point is below 256. Then a haystack code point of
// 256 or more provably cannot occur in the needle, so a full pattern-length skip
// is sound. Any other needle falls to an anchor linear scan. For ev_str_find8
// the table is unconditionally sound (bytes are below 256).

#include "EV_strfind_native.hpp"

#include <string.h>   // memcmp
#include <stdbool.h>

/* The contract is in EV_strfind_native.hpp. */
int64_t ev_str_find32(const char32_t* src, int64_t start, int64_t hlen,
                      const char32_t* needle, int64_t nlen) {
    if (nlen <= 0) return 0;          // empty needle matches at view start
    if (nlen > hlen) return -1;       // needle longer than the view

    const char32_t* hay = src + start;
    const int64_t   last = nlen - 1;
    const int64_t   mid  = nlen / 2;
    const char32_t  f = needle[0];
    const char32_t  l = needle[last];
    const char32_t  m = needle[mid];
    const int64_t   limit  = hlen - nlen;
    const size_t    nbytes = (size_t) nlen * sizeof(char32_t);

    // Is the needle confined to the byte-sized alphabet slice [0,256)?
    bool small = true;
    for (int64_t k = 0; k < nlen; ++k) {
        if (needle[k] >= 256) { small = false; break; }
    }

    if (small) {
        int64_t skip[256];
        for (int64_t c = 0; c < 256; ++c) skip[c] = nlen;
        for (int64_t k = 0; k < last; ++k) skip[(int32_t) needle[k]] = last - k;
        int64_t i = 0;
        while (i <= limit) {
            // The anchors (first / last / middle) gate the full memcmp.
            if (hay[i] == f && hay[i + last] == l && hay[i + mid] == m &&
                memcmp(hay + i, needle, nbytes) == 0) {
                return i;
            }
            const char32_t bc = hay[i + last];   // Horspool bad-character skip
            i += (bc < 256) ? skip[(int32_t) bc] : nlen;
        }
        return -1;
    }

    // A needle with a code point of 256 or more: anchor linear scan (always correct, no skip table).
    for (int64_t i = 0; i <= limit; ++i) {
        if (hay[i] == f && hay[i + last] == l && hay[i + mid] == m &&
            memcmp(hay + i, needle, nbytes) == 0) {
            return i;
        }
    }
    return -1;
}

/* The contract is in EV_strfind_native.hpp. */
int64_t ev_str_find8(const uint8_t* src, int64_t start, int64_t hlen,
                     const uint8_t* needle, int64_t nlen) {
    if (nlen <= 0) return 0;
    if (nlen > hlen) return -1;

    const char8_t* hay = src + start;
    const int64_t  last = nlen - 1;
    const int64_t  mid  = nlen / 2;
    const char8_t  f = needle[0];
    const char8_t  l = needle[last];
    const char8_t  m = needle[mid];
    const int64_t  limit  = hlen - nlen;
    const size_t   nbytes = (size_t) nlen * sizeof(char8_t);

    int64_t skip[256];
    for (int64_t c = 0; c < 256; ++c) skip[c] = nlen;
    for (int64_t k = 0; k < last; ++k) skip[(int32_t) needle[k]] = last - k;
    int64_t i = 0;
    while (i <= limit) {
        if (hay[i] == f && hay[i + last] == l && hay[i + mid] == m &&
            memcmp(hay + i, needle, nbytes) == 0) {
            return i;
        }
        i += skip[(int64_t) hay[i + last]];   // bytes always < 256
    }
    return -1;
}
