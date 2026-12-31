// EV_forever.hpp — storage that lives until the process ends.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Envzn never registers a static destructor (graceful-exit design, P1; gh #752).
// A C++ static of a type with a destructor registers that destructor with
// `__cxa_atexit`, and `exit` runs it while threads the program started may
// still be reading the object, so a thread that is still running reads freed
// memory. `_ev_forever<T>` builds its `T` in raw storage of its own and has no
// destructor at all, so it is trivially destructible: the compiler registers
// nothing for it at any optimization level, and the `T` is never destroyed.
// Nothing observable is lost, because Envzn output is unbuffered `write(2)` and
// the operating system reclaims memory and descriptors when the process ends.
//
// Why raw storage and not a union with an empty destructor: an empty destructor
// is still a user-provided one, so an unoptimized build registers it with
// `__cxa_atexit` (one call per static: 192 in the dev-profile kernel). The call
// is harmless, but it defeats the check that nothing is registered
// (tests/test_static_teardown.py), which is the only regression guard P1 has.
//
// It is plain portable C++ (C++17 and later) and needs no compiler flag. The
// emitter writes it for every function-local static and every kernel
// singleton; the hand-written natives use it for their own statics.
// Thread-local objects are not wrapped: their destructors run on their own
// thread, at its exit.
//
// A header of its own, at global scope, rather than part of EV_handles.hpp:
// EV_debug_borrow.hpp uses it, is included by ENVZN.hpp before EV_handles.hpp,
// and is also compiled on its own (tests/test_debug_borrow.py).
#ifndef EV_FOREVER_HPP
#define EV_FOREVER_HPP

#include <new>
#include <type_traits>
#include <utility>

namespace ENVZN {

// Does:    holds one T, built from the constructor's arguments in storage of its
//          own, that is never destroyed.
// When:    a static (function-local or namespace-scope) whose storage a thread
//          may still read while the process exits. Read the object as `.v`.
// Expects: a: the arguments of one of T's constructors (none: T's default
//          constructor). T's own constructor is what runs.
// Returns: the holder; `.v` is the T.
// Frees:   nothing, ever: the holder is trivially destructible, so T's destructor
//          never runs and no `__cxa_atexit` registration is made, at any
//          optimization level.
// Fails:   as T's constructor fails.
// Panics:  as T's constructor panics; the storage then holds no T, and `.v` is
//          never read, because the static's initialization did not complete.
template <class T>
struct _ev_forever {
    alignas(T) mutable unsigned char _raw[sizeof(T)];
    T& v;
    template <class... A>
    explicit _ev_forever(A&&... a)
        : v(*::new (static_cast<void*>(_raw)) T(std::forward<A>(a)...)) {}
    _ev_forever(const _ev_forever&) = delete;
    _ev_forever& operator=(const _ev_forever&) = delete;
};

} // namespace ENVZN

#endif // EV_FOREVER_HPP
