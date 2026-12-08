// EV_type.c — `ev_is`, the IS-A question every lens check asks, and the trapping
// default of every lens dispatcher (EV_type.h).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
#include "EV_type.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Does:    whether two descriptors name the same type, by content.
// When:    every comparison in ev_is; one type can have a descriptor per image.
// Expects: a, b: descriptors, neither NULL.
// Returns: 1 when the name hashes and then the names match; else 0.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static int ev_type_same(const EvType *a, const EvType *b)
{
    return a->name_hash == b->name_hash && strcmp(a->name, b->name) == 0;
}

/* The contract is in EV_type.h. */
int ev_is(const EvType *type, const EvType *target)
{
    if (type == NULL || target == NULL) {
        return 0;
    }
    for (const EvType *t = type; t != NULL; t = t->parent) {
        if (ev_type_same(t, target)) {
            return 1;
        }
    }
    for (uint32_t i = 0; i < type->n_lenses; i++) {
        if (ev_type_same(type->lenses[i], target)) {
            return 1;
        }
    }
    return 0;
}

// Does:    writes `text` to standard error, retrying a short write.
// When:    the dispatch-miss report, which must not allocate or format.
// Expects: text: a NUL-terminated string.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: it stops at the first failed write.
// Panics:  never.
static void ev_type_write(const char *text)
{
    size_t n = strlen(text);
    while (n > 0) {
        ssize_t w = write(2, text, n);
        if (w <= 0) {
            return;
        }
        text += w;
        n -= (size_t)w;
    }
}

/* The contract is in EV_type.h. */
void ev_panic_dispatch_miss(const void *self, const char *method)
{
    const EvType *t = ev_tag_of(self);
    ev_type_write("envzn: fatal: no dispatch case for ");
    ev_type_write(t != NULL && t->display_fullname != NULL ? t->display_fullname : "an untagged object");
    ev_type_write(" in ");
    ev_type_write(method != NULL ? method : "?");
    ev_type_write(" (a compiler defect: the executable's completeness check should have refused this build)\n");
    abort();
}
