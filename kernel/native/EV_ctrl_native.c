// EV_ctrl_native.c — control-block operations behind Envzn's heap object model.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C, for the same reason EV_atomic_native.c is: this file uses
// `_Atomic`, the C11 type qualifier.
//
// The declarations, the contracts and the full rationale are in
// EV_ctrl_native.hpp.
#include "EV_ctrl_native.hpp"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>   /* offsetof — used by the layout asserts below */
#include <stdint.h>
#include "EV_memory.h"

// ── The layout, mirrored, and what the asserts below can and cannot prove ────
//
// This is a second definition of a struct that EV_handles.hpp also declares
// (`_ev_ctrl`). A second copy can only agree or be a bug, so the duplication is
// deliberately loud. It would go away if this file owned the struct outright
// and EV_handles.hpp held it as an opaque pointer, which needs a few more
// accessors here (weak retain and release, strong retain and release, is-alive).
//
// WHAT THE STATIC ASSERTS PROVE, AND WHAT THEY DO NOT. `_Static_assert` here
// and `static_assert` beside the other definition pin `sizeof` and every
// `offsetof`, so a field added, reordered or resized on one side is a build
// failure and not memory corruption discovered at run time.
//
// They do not prove that `std::atomic<uint32_t>` and `_Atomic uint32_t`
// interoperate. Matching size and offset is necessary, not sufficient: two
// types could agree on layout and still disagree on representation or on which
// lock-free path they take. Every mainstream implementation makes them
// compatible, and neither language standard guarantees it. The asserts narrow
// the risk; only the opaque-pointer form would remove it. A green build is not
// a proof.
struct _ev_ctrl_c {
    _Atomic bool     alive;
    _Atomic uint32_t weak_count;
    _Atomic uint32_t strong_count;
};

_Static_assert(sizeof(struct _ev_ctrl_c) == 12,
               "control block must stay 12 bytes — EV_handles.hpp disagrees");
_Static_assert(offsetof(struct _ev_ctrl_c, alive) == 0,
               "control-block field order changed on one side only");
_Static_assert(offsetof(struct _ev_ctrl_c, weak_count) == 4,
               "control-block field order changed on one side only");
_Static_assert(offsetof(struct _ev_ctrl_c, strong_count) == 8,
               "control-block field order changed on one side only");

// ── Allocation ────────────────────────────────────────────────────────────────
//
// From the runtime's one allocator (EV_memory.h), so an out-of-memory control block
// gets the same one-line report as every other block, and raises
// ENVZN:OutOfMemoryError under EV_OOM_RAISE. ev_malloc never returns NULL for a
// non-zero size, so there is no NULL for a caller to check. Default alignment
// (2 * sizeof(void*)) covers the block's atomics.

/* The contract is in EV_ctrl_native.hpp. */
void* ev_ctrl_new(bool alive, uint32_t weak_count, uint32_t strong_count) {
    struct _ev_ctrl_c* c = (struct _ev_ctrl_c*)ev_malloc(sizeof(struct _ev_ctrl_c), 0);
    // atomic_init, not plain assignment: initialising an _Atomic object by
    // assignment is not guaranteed to establish the atomic's invariants.
    // Non-atomic by design: no other thread can observe a block that has not
    // been returned yet, and `alive` is published separately anyway.
    atomic_init(&c->alive, alive);
    atomic_init(&c->weak_count, weak_count);
    atomic_init(&c->strong_count, strong_count);
    return c;
}

/* The contract is in EV_ctrl_native.hpp. */
void ev_ctrl_publish(void* ctrl) {
    struct _ev_ctrl_c* c = (struct _ev_ctrl_c*)ctrl;
    // Release: everything the INIT wrote to the object must be visible to a
    // thread that acquires `alive` and then reads the object.
    atomic_store_explicit(&c->alive, true, memory_order_release);
}

/* The contract is in EV_ctrl_native.hpp. */
void ev_ctrl_expire(void* ctrl) {
    struct _ev_ctrl_c* c = (struct _ev_ctrl_c*)ctrl;
    // Release, and before the object dies: an observer that acquires `alive`
    // and reads false must not then touch storage that is about to be freed.
    atomic_store_explicit(&c->alive, false, memory_order_release);
}

/* The contract is in EV_ctrl_native.hpp. */
void ev_ctrl_drop(void* ctrl) {
    struct _ev_ctrl_c* c = (struct _ev_ctrl_c*)ctrl;
    // Acquire-release: the release half publishes this owner's writes to
    // whoever frees the block; the acquire half makes every other owner's
    // writes visible to this thread when it is the one that frees it. `== 1`
    // means the value before the subtraction was 1: this was the last slot.
    if (atomic_fetch_sub_explicit(&c->weak_count, 1, memory_order_acq_rel) == 1) {
        ev_free(c);
    }
}
