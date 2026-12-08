// EV_shadowstack.hpp — the scope guard over the C shadow stack behind STACKTRACE.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The stack itself is C: `ev_shadow_push` / `ev_shadow_pop` / `ev_shadow_print` in EV_shadow.c,
// declared by EV_shadow.h, which ENVZN.hpp includes at global scope. Under `-debug` the compiler
// puts a `_ev_frame_guard` at the top of every method, INIT, CLEANUP and conversion-operator
// body; its constructor pushes and its destructor pops, so an early RETURN and an unwinding
// panic both pop. A `STACKTRACE` statement becomes a call to `_ev_stacktrace_print`.
//
// Only code built with `-debug` uses this file. It has no namespace of its own: ENVZN.hpp
// includes it from inside `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// The scope guard. One per active body under `-debug`. It cannot be copied.
//
// Does:    pushes a frame when constructed and pops it when destroyed.
// When:    the scope of every body, in a -debug build.
// Expects: m, f: literals that outlive the frame (the body's name and file). l: the line.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: a frame past the array ceiling is not recorded.
// Panics:  out of memory only.
struct _ev_frame_guard {
    _ev_frame_guard(const char* m, const char* f, int l) { ::ev_shadow_push(m, f, l); }
    ~_ev_frame_guard() { ::ev_shadow_pop(); }
    _ev_frame_guard(const _ev_frame_guard&) = delete;
    _ev_frame_guard& operator=(const _ev_frame_guard&) = delete;
};

// The STACKTRACE statement. The stream argument is ignored: the trace goes to fd 2, as every
// debug write does.
//
// Does:    writes this thread's stack to standard error, innermost first.
// When:    a STACKTRACE statement.
// Expects: a stream, which is not used.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: a write error is dropped.
// Panics:  never.
inline void _ev_stacktrace_print(std::ostream&) { ::ev_shadow_print(); }
