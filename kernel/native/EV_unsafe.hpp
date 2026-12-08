// EV_unsafe.hpp — the runtime type behind the UNSAFE primitives.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// `_UnsafeHandle<T>` is what an `UNSAFE.HANDLE`, `UNSAFE.MUTEX` or
// `UNSAFE.CONDVAR` value is at run time. It wraps a raw pointer
// (`void*`) and exposes:
//   - `operator->()`: checks for null before the dereference, and
//     raises `EmptyHandleError` on null
//   - `get()`: the same check, returning the typed pointer
//   - an explicit conversion to bool, for an `if (handle)` test that
//     must not raise
//
// `EmptyHandleError` is a kernel class extending `Error`
// (kernel/src/EmptyHandleError.ev), so an Envzn `TRY` with a
// `RECOVER (EmptyHandleError e)` clause catches it.
//
// This file has no namespace of its own: ENVZN.hpp includes it from
// inside `namespace ENVZN { ... }`, as it does EV_handles.hpp.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in
// this order: Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#include <cstdint>

// Declared here; the kernel's emitted class headers carry the
// definition, a subclass of Error.
class EmptyHandleError;

// _UnsafeHandle<T>: a checked wrapper for a raw pointer that crosses
// the FOREIGN boundary. It is the run-time type of UNSAFE.HANDLE
// (T = void), UNSAFE.MUTEX (T = pthread_mutex_t) and UNSAFE.CONDVAR
// (T = pthread_cond_t).
//
// Construction: null by default. A native `_create()` call's result
// is assigned through the converting constructor.
//
// Dereference: `operator->()` and `get()` check for null before they
// yield the typed pointer. A null raises EmptyHandleError, which an
// Envzn TRY at the call site can RECOVER.
template<typename T>
struct _UnsafeHandle {
    void* ptr;

    // Does:    makes a null handle.
    // When:    a field or local of an UNSAFE type before it is assigned.
    // Expects: nothing.
    // Returns: a handle whose pointer is null.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    _UnsafeHandle() noexcept : ptr(nullptr) {}

    // Implicit, so the result of a native call
    // (`UNSAFE.HANDLE h = FOREIGN::ev_xxx_create()`) binds to it. The
    // safety is at the Envzn source level, where the type must carry
    // the UNSAFE adjective; nothing here gates it.
    //
    // Does:    wraps a raw pointer.
    // When:    a native function's pointer result becomes an UNSAFE value.
    // Expects: p: the pointer, or null.
    // Returns: a handle holding `p`.
    // Frees:   nothing; the handle does not own the pointee.
    // Fails:   never.
    // Panics:  never.
    _UnsafeHandle(void* p) noexcept : ptr(p) {}

    // Implicit, so `FOREIGN::ev_xxx(handle)` passes just a pointer. It
    // skips the null check by design: a native destroy function must
    // tolerate null, and the UNSAFE adjective in the source is the
    // discipline.
    //
    // Does:    the raw pointer, unchecked.
    // When:    the handle is an argument to a native function.
    // Expects: nothing.
    // Returns: the pointer, which may be null.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    operator void*() const noexcept { return ptr; }

    // Does:    whether the handle is non-null.
    // When:    an `if (handle)` test that must not raise.
    // Expects: nothing.
    // Returns: true when the pointer is not null.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    explicit operator bool() const noexcept { return ptr != nullptr; }

    // The two checked reads. Their bodies are at the end of
    // EV_helpers.hpp, where EmptyHandleError is a complete type.
    //
    // Does:    the typed pointer, after a null check.
    // When:    a method call or field read through the handle.
    // Expects: a non-null handle.
    // Returns: the pointer, as T*.
    // Frees:   nothing.
    // Fails:   never returns null.
    // Panics:  EmptyHandleError on a null handle.
    // Applies to: operator->, get
    T* operator->() const;
    T* get() const;
};
