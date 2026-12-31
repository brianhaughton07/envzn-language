// EV_debug_borrow.hpp — the `-debug` run-time borrow table.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// A debug-only side table, keyed by address, that catches at run time the
// borrow violations the compiler cannot prove at compile time. The main case is
// aliasing through a computed index: `MUTABLE REFERENCE a =@ coll[i]` and
// `REFERENCE b =@ coll[j]` are safe if and only if `i != j`, which the compiler
// cannot know. At run time both resolve to a concrete referent address; if they
// collide, the table sees two live borrows of one address that break the rule
// "many readers or one writer", and it aborts with a precise message.
//
// It is keyed by the referent's address (the raw pointer value of the `=@`
// handle), not by a field on the referent, so object layout is unchanged. It is
// header-only, inline, with function-local statics: a build that creates no
// `Guard` (every build without `-debug`) instantiates none of this, so it costs
// nothing there. The compiler creates a `Guard` only when `-debug` is set and
// the build is not `-prod`.
//
// ENVZN.hpp includes this at global scope, alongside the other runtime shims.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#ifndef EV_DEBUG_BORROW_HPP
#define EV_DEBUG_BORROW_HPP

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "EV_forever.hpp"

namespace ENVZN {
namespace _debug_borrow {

// Live-borrow counts for one referent address.
struct Entry {
    int shared = 0;    // live REFERENCE (read) borrows
    int mut = 0;       // live MUTABLE REFERENCE (write) borrows
};

// Does:    the mutex that guards the table.
// When:    every acquire and release.
// Expects: nothing.
// Returns: the one mutex, created on first use and never destroyed: a task
//          thread still running at exit may hold it (graceful-exit design, P1).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
inline std::mutex& _mtx() {
    // DEAD-CANDIDATE 2026-12-30 a static std::mutex registers its destructor at exit (gh #752):
    //     static std::mutex m;            // guards the table across spawned tasks
    //     return m;
    static _ev_forever<std::mutex> m;   // guards the table across spawned tasks
    return m.v;
}

// Does:    the table of live borrows, by referent address.
// When:    every acquire and release, with the mutex held.
// Expects: nothing.
// Returns: the one table, created on first use and never destroyed, for the
//          same reason as the mutex.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
inline std::unordered_map<const void*, Entry>& _tbl() {
    // DEAD-CANDIDATE 2026-12-30 a static map registers its destructor at exit (gh #752):
    //     static std::unordered_map<const void*, Entry> t;
    //     return t;
    static _ev_forever<std::unordered_map<const void*, Entry>> t;
    return t.v;
}

// Does:    reports a borrow violation to standard error and aborts.
// When:    acquire finds a borrow that breaks the rule.
// Expects: addr: the referent. what: the rule broken. file, line: the borrow's source position.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it aborts.
// Panics:  never; it aborts.
inline void _violation(const void* addr, const char* what,
                       const char* file, int line) {
    std::fprintf(stderr,
        "evolve: -debug borrow violation at %s:%d — %s (referent %p)\n",
        (file && *file) ? file : "<unknown>", line, what, addr);
    std::fflush(stderr);
    std::abort();
}

// Register a new borrow of `addr`. The rule is many readers or one writer: a
// new mutable borrow conflicts with any existing borrow, and a new shared
// borrow conflicts with an existing mutable one.
//
// Does:    records one more live borrow of `addr`.
// When:    a `=@` reference local comes into scope (Guard's constructor).
// Expects: addr: the referent, or nullptr (an unbound handle, ignored).
//          is_mut: true for MUTABLE REFERENCE. file, line: the source position.
// Returns: nothing.
// Frees:   nothing.
// Fails:   aborts the program on a conflicting borrow.
// Panics:  never; it aborts.
inline void acquire(const void* addr, bool is_mut,
                    const char* file, int line) {
    if (!addr) return;
    std::lock_guard<std::mutex> g(_mtx());
    Entry& e = _tbl()[addr];
    if (is_mut) {
        if (e.shared > 0 || e.mut > 0)
            _violation(addr,
                "MUTABLE REFERENCE taken while the referent is already borrowed",
                file, line);
        e.mut++;
    } else {
        if (e.mut > 0)
            _violation(addr,
                "REFERENCE taken while the referent is mutably borrowed",
                file, line);
        e.shared++;
    }
}

// Does:    ends one live borrow of `addr`, and forgets the address when none is left.
// When:    a `=@` reference local goes out of scope (Guard's destructor).
// Expects: addr: the referent, or nullptr (ignored). is_mut: as it was acquired.
// Returns: nothing.
// Frees:   the table's entry for `addr`, when its last borrow ends.
// Fails:   never; an address that is not in the table is ignored.
// Panics:  never.
inline void release(const void* addr, bool is_mut) {
    if (!addr) return;
    std::lock_guard<std::mutex> g(_mtx());
    auto it = _tbl().find(addr);
    if (it == _tbl().end()) return;
    if (is_mut) { if (it->second.mut > 0)    it->second.mut--; }
    else        { if (it->second.shared > 0) it->second.shared--; }
    if (it->second.shared == 0 && it->second.mut == 0)
        _tbl().erase(it);
}

// The scope guard the compiler places next to each `=@` reference local. It
// registers the referent when constructed and releases it at the end of the
// scope, which is exactly the borrow's lexical lifetime. It cannot be copied or
// moved.
//
// Does:    holds one borrow of a referent for the length of a scope.
// When:    each `=@` reference local, in a -debug build.
// Expects: addr, is_mut, file, line: as acquire.
// Returns: nothing.
// Frees:   nothing; it releases the borrow when destroyed.
// Fails:   aborts the program on a conflicting borrow.
// Panics:  never; it aborts.
struct Guard {
    const void* a;
    bool m;
    Guard(const void* addr, bool is_mut, const char* file, int line)
        : a(addr), m(is_mut) { acquire(a, m, file, line); }
    ~Guard() { release(a, m); }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&&) = delete;
    Guard& operator=(Guard&&) = delete;
};

}  // namespace _debug_borrow
}  // namespace ENVZN

#endif  // EV_DEBUG_BORROW_HPP
