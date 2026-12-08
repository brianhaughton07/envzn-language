// EV_unsafe_concurrency_native.hpp — the scope guard over the pthread mutex
// shim. The C declarations are in EV_unsafe_concurrency_native.h and their
// bodies in EV_unsafe_concurrency_native.c; this file adds `_ev_lock_guard`,
// which needs a destructor and so cannot be written in C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The Envzn `Mutex` / `ThreadCondition` kernel classes wrap `UNSAFE.MUTEX` /
// `UNSAFE.CONDVAR` fields and call the `ev_mutex_*` / `ev_cond_*` functions
// declared in the .h. A SYNCHRONIZED block is compiled to an
// `ENVZN::_ev_lock_guard` in the block's scope: it locks when constructed and
// unlocks when destroyed, on every exit from the block.
//
// Position: ENVZN.hpp includes this at global scope (before `namespace ENVZN {`),
// so the guard is wrapped in `namespace ENVZN` here to get that name.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#include "EV_unsafe_concurrency_native.h"   // the C-ABI ev_mutex_* / ev_cond_* decls

// _ev_lock_guard: a scope guard for a mutex. It cannot be copied or moved.
//
// Does:    locks the mutex when constructed and unlocks it when destroyed.
// When:    the scope of a SYNCHRONIZED block.
// Expects: m: a live mutex handle this thread does not hold; nullptr is undefined.
// Returns: nothing.
// Frees:   nothing; the mutex stays its owner's.
// Fails:   never reports; relocking from the same thread deadlocks.
// Panics:  never.
namespace ENVZN {

struct _ev_lock_guard {
    void* m_;
    explicit _ev_lock_guard(void* m) noexcept : m_(m) { ::ev_mutex_lock(m); }
    ~_ev_lock_guard() noexcept { ::ev_mutex_unlock(m_); }
    _ev_lock_guard(const _ev_lock_guard&)            = delete;
    _ev_lock_guard& operator=(const _ev_lock_guard&) = delete;
    _ev_lock_guard(_ev_lock_guard&&)                 = delete;
    _ev_lock_guard& operator=(_ev_lock_guard&&)      = delete;
};

}  // namespace ENVZN
