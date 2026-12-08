// EV_type.h — the per-class type descriptor and the IS-A question asked of it.
// Written as C, part of the kernel's C floor; read by the emitted code (through
// ENVZN.hpp) and by the C panic substrate (through EV_personality.h).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// One descriptor per object class and instantiation, a constant the compiler emits.
// Every object's first field, `_classname`, points at its CONCRETE class's
// descriptor; a parent or interface type is a lens over that same object, never a
// conversion. The same record is what a RECOVER clause tests, so lenses and
// panics share one identity rule.
//
// Identity is by CONTENT, never by address: `libENVZN` is a dylib, so one type can
// exist as two descriptors in two images. Every comparison reads `name_hash`, then
// confirms with `name`, so a hash collision can never answer yes.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EvType {
    uint64_t name_hash;               // FNV-1a 64 of `name`
    const char *name;                 // the type symbol, e.g. "ENVZN:Queue[ENVZN:String]"
    const struct EvType *parent;      // the EXTENDS chain; NULL at a root
    const struct EvType *const *lenses;  // every interface the class has, transitively
    uint32_t n_lenses;

    // What runtime IDENTITY shows: the class as a developer writes it, short
    // ("Array[String]") and qualified ("ENVZN::Array[ENVZN::String]").
    const char *display_name;
    const char *display_fullname;

    // The class's own Identity record (the kernel STRUCT `Identity`): runtime
    // IDENTITY of a lens-held object returns it, with currentLens naming the
    // lens. NULL on an interface and a value class.
    const void *(*identity)(void);
} EvType;

// Does:    whether an object of type `type` can be seen through `target`.
// When:    an IS test, a narrowing, a RECOVER clause.
// Expects: type, target: descriptors, or NULL.
// Returns: 1 when `target` is `type`, an ancestor or one of its lenses; else 0.
// Frees:   nothing.
// Fails:   never; NULL on either side is 0.
// Panics:  never.
int ev_is(const EvType *type, const EvType *target);

// Does:    the concrete class descriptor of an object: its first word.
// When:    reading the class of an object held through a lens.
// Expects: self: an object pointer, or NULL.
// Returns: the descriptor; NULL for NULL.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static inline const EvType *ev_tag_of(const void *self)
{
    return self != NULL ? *(const EvType *const *)self : NULL;
}

// The `default` arm of every lens dispatcher. The executable's completeness check
// gives every class held through a lens a case, so reaching this is a compiler
// defect: it names the object's class and the method, and aborts. There is no
// recovery path and no fallback.
//
// Does:    reports a lens dispatcher's missing case (the class and method), then aborts.
// When:    only a dispatcher's `default` arm; reaching it is a compiler defect.
// Expects: self: the object. method: the method's name.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it aborts.
// Panics:  never; it aborts.
#ifdef __cplusplus
[[noreturn]]
#else
_Noreturn
#endif
void ev_panic_dispatch_miss(const void *self, const char *method);

#ifdef __cplusplus
}
#endif
