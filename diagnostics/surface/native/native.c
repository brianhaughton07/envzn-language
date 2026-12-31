// native.c — the C side of native.h: deterministic stub data, no real I/O.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "native.h"

int32_t fs_echo_len(const char *s) {
    return s ? (int32_t)strlen(s) : 0;
}

int32_t fs_fill(char *buf, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        buf[i] = (char)('a' + (i % 26));
    }
    return n;
}

const char **fs_split(const char *s) {
    (void)s;
    static const char *parts[] = {"alpha", "beta", "gamma", NULL};
    return parts;
}

const char **fs_pairs(const char *s) {
    (void)s;
    static const char *kv[] = {"one", "1", "two", "2", NULL};
    return kv;
}

// gh #384 — the CALLEE-ALLOCATED forms. Every element string and the outer array
// come from malloc, so the binding (`$(fs_counted_free)`) owes a free for each: a
// String[] of n strings is n + 1 frees, a Dictionary of p pairs 2p + 1.
// `fs_counted_free` frees and counts, so the test can see every one happened.
static int32_t fs_freed = 0;

static char *fs_dup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = (char *)malloc(n);
    memcpy(d, s, n);
    return d;
}

const char **fs_split_heap(const char *s) {
    (void)s;
    const char **out = (const char **)malloc(4 * sizeof(const char *));
    out[0] = fs_dup("alpha");
    out[1] = fs_dup("beta");
    out[2] = fs_dup("gamma");
    out[3] = NULL;
    return out;
}

const char **fs_pairs_heap(const char *s) {
    (void)s;
    const char **out = (const char **)malloc(5 * sizeof(const char *));
    out[0] = fs_dup("one");
    out[1] = fs_dup("1");
    out[2] = fs_dup("two");
    out[3] = fs_dup("2");
    out[4] = NULL;
    return out;
}

void fs_counted_free(void *p) {
    ++fs_freed;
    free(p);
}

int32_t fs_freed_count(void) {
    int32_t n = fs_freed;
    fs_freed = 0;
    return n;
}
