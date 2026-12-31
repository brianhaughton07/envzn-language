// EV_task_native.hpp — the runtime under the `Task` class (Task.ev) and
// the CONCURRENT block.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// It holds two things: the thread-local "current task" that the `currentTask`
// identifier reads, and `_ev_task_scope`, which owns the threads a CONCURRENT
// block starts. That is the whole of the thread-local state: one pointer.
//
// Task.sleep is not here. It is `ev_thread_sleep_ms`
// (EV_unsafe_concurrency_native.h), which Task.ev binds with FOREIGN BIND.
//
// This file has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`, before EV_kernel_includes.hpp, so the kernel's
// Task class sees the thread-local. Emitted code names it
// `ENVZN::_ev_current_task`. The system headers it needs (<atomic>, <thread>,
// <utility>) come from ENVZN.hpp's includes at global scope; never include
// them here, because this file is read inside a namespace.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// Declared here; the kernel's emitted Task header defines the class. This
// file comes earlier, and the pointer below needs only the name.
class Task;

// The "current task" of each OS thread. A PARALLEL body's entry code sets it
// before the body runs and clears it after, so `currentTask` always names the
// right Task for the calling thread. It is null on any thread that is not
// inside a CONCURRENT body (the main thread, a RawThread); the compiler
// refuses a `currentTask` that could be read on such a thread.
//
// `inline`, so the definition can live in this header; `thread_local` makes
// it one pointer per OS thread.
inline thread_local Task* _ev_current_task = nullptr;

// `_ev_task_scope`: the scope object of a `CONCURRENT { … }` block. The block
// has one of these on the stack; each `PARALLEL { … }` inside it becomes a call
// to `spawn(...)`, which starts an `_ev_thread`. The destructor joins every
// thread before the scope ends, so a CONCURRENT block never exits with work
// still running.
//
// The threads are kept in an `EvArr` (EV_arr.h), each `_ev_thread` constructed
// in place. Growing the array moves bytes, which relocates an `_ev_thread`
// soundly: it is a `pthread_t` and a flag, and holds no pointer to itself. The
// array is built by appending and never copied; each thread is joined, then
// destroyed, before the block is freed.
//
// A PANIC in a PARALLEL body must not cross its thread's boundary (that would
// end the program), so each body catches what escapes it and hands it to
// `capture_failure`. `join_and_propagate`, called at the end of the CONCURRENT
// body, joins every sibling and then raises the first captured failure again
// on the joining thread, so a PANIC inside a PARALLEL leaves the CONCURRENT
// block like any other PANIC. Every sibling is joined before the failure is
// raised; a failing task does not cancel the others.
//
// The scope lives on the stack and cannot be copied or moved.
struct _ev_task_scope {
    EvArr                _tasks{};         // slots of `_ev_thread`, [0, length) live
    std::mutex           _fail_mutex;
    std::exception_ptr   _first_failure;   // first escaping task exception; null if none
    // This thread's recover-stack top when the CONCURRENT began (EV_handles.hpp). Every
    // task's PARENT_LINK continues there: a task's failure is raised again at the join,
    // outside any TRY the body opened after the scope was built, so only the RECOVERs
    // enclosing the whole CONCURRENT can catch it.
    const _ev_recover_frame* _parent_top = _ev_rf_top;
    // Whether the CONCURRENT began inside a drop. A task spawned inside a drop runs as
    // inside one, so its waits do not raise ProgramStop while the drop that is waiting
    // for it cannot be unwound (graceful-exit design, P5).
    bool _in_drop = ::ev_drop_depth() > 0;

    _ev_task_scope() = default;
    _ev_task_scope(const _ev_task_scope&)            = delete;
    _ev_task_scope& operator=(const _ev_task_scope&) = delete;
    _ev_task_scope(_ev_task_scope&&)                 = delete;
    _ev_task_scope& operator=(_ev_task_scope&&)      = delete;

    // The safety net. A failure normally leaves through
    // `join_and_propagate()`; this destructor must never throw, so it only
    // joins, dropping a failure that is still captured. It matters when
    // `join_and_propagate()` was skipped: a PANIC raised in the CONCURRENT body
    // itself, outside any PARALLEL task, unwinding through this scope.
    //
    // Does:    joins every thread, destroys them and frees their array.
    // When:    the CONCURRENT block's scope ends, normally or by unwinding.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   the threads and the array that held them.
    // Fails:   never.
    // Panics:  never; a captured failure that was not raised is dropped.
    ~_ev_task_scope() noexcept {
        join_all();
        _ev_thread* t = static_cast<_ev_thread*>(_tasks.data);
        for (int64_t i = 0; i < _tasks.length; ++i) std::destroy_at(t + i);
        ev_arr_free(&_tasks);
    }

    // `body` is the callable the compiler makes from a PARALLEL block. It is
    // responsible for setting `_ev_current_task`, running the developer's
    // PARALLEL body, and clearing the pointer again.
    //
    // Does:    starts a thread that runs `body`, and records it in the scope. The
    //          thread first links its recover stack to the frames that enclose the
    //          CONCURRENT, and enters a drop when the CONCURRENT began inside one.
    // When:    each PARALLEL block of the CONCURRENT block.
    // Expects: body: a callable taking no arguments.
    // Returns: nothing.
    // Frees:   nothing; the destructor joins and destroys the thread.
    // Fails:   aborts the program when the array of threads cannot grow;
    //          throws `std::system_error` when the thread cannot start.
    // Panics:  out of memory only.
    template <class Body>
    void spawn(Body&& body) {
        // -1 only past the largest block the array allows for this size; ev_malloc
        // itself never returns short (EV_memory.h), so this is the one refusal there is.
        if (ev_arr_reserve(&_tasks, _tasks.length + 1, sizeof(_ev_thread), alignof(_ev_thread)) < 0) {
            std::abort();
        }
        // DEAD-CANDIDATE 2026-12-30 the body now runs under its recover link and drop state:
        //     ::new (static_cast<void*>(static_cast<_ev_thread*>(_tasks.data) + _tasks.length))
        //         _ev_thread(std::forward<Body>(body));
        const _ev_recover_frame* parent_top = _parent_top;
        ::new (static_cast<void*>(static_cast<_ev_thread*>(_tasks.data) + _tasks.length))
            _ev_thread([parent_top, in_drop = _in_drop, b = std::forward<Body>(body)]() mutable {
                _ev_parent_link_guard link(parent_top);
                if (in_drop) {
                    _ev_drop_guard drop;   // the spawner's drop, inherited
                    b();
                } else {
                    b();
                }
            });
        _tasks.length += 1;
    }

    // Does:    keeps the first failure that escaped a PARALLEL body.
    // When:    a PARALLEL body's catch-all, on that body's thread.
    // Expects: eptr: the failure that escaped.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never; a later sibling's failure is dropped, so the scope
    //          raises one failure, as a PANIC outside a CONCURRENT block would.
    // Panics:  never.
    void capture_failure(std::exception_ptr eptr) noexcept {
        std::lock_guard<std::mutex> lock(_fail_mutex);
        if (!_first_failure) _first_failure = eptr;
    }

    // Does:    joins every thread, then raises the first captured failure, if any.
    // When:    the end of the CONCURRENT body.
    // Expects: nothing.
    // Returns: nothing, when no task failed.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  the first failure a PARALLEL body let escape, raised on this
    //          thread: it unwinds the enclosing frames, runs their CLEANUPs, and
    //          an enclosing RECOVER can catch it.
    // Does:    joins every thread, raising nothing: a captured failure stays
    //          captured, and the destructor drops it.
    // When:    `_ev_scope_join_guard`'s destructor, while the CONCURRENT body
    //          unwinds, so every task has ended before a local it can name drops.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never. join_all joins only a thread that is still joinable, so a
    //          second call (the later join_and_propagate, the destructor) is a no-op.
    // Panics:  never.
    void join_all_for_unwind() noexcept { join_all(); }

    void join_and_propagate() {
        join_all();
        if (_first_failure) {
            std::exception_ptr eptr = _first_failure;
            _first_failure = nullptr;   // consumed, so the destructor does not see it again
            std::rethrow_exception(eptr);
        }
    }

private:
    // Does:    waits for every thread that is still joinable.
    // When:    join_and_propagate, and the destructor.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    void join_all() noexcept {
        _ev_thread* t = static_cast<_ev_thread*>(_tasks.data);
        for (int64_t i = 0; i < _tasks.length; ++i) {
            if (t[i].joinable()) t[i].join();
        }
    }
};

// `_ev_scope_join_guard`: joins a CONCURRENT's tasks when the body's scope ends, at the
// body's own block level (gh #753). The emitter declares one right after each top-level
// statement of the body that spawns on the scope, so it is destroyed BEFORE every
// local declared ahead of it, which the spawned tasks capture by reference. On the
// normal path the tasks were already joined by `join_and_propagate()`, and the join is
// a no-op; on an unwind (a PANIC in the body itself) it is the join that keeps a task
// from reading a dropped local.
//
// Does:    joins every task of `s`, on destruction.
// When:    the end of the CONCURRENT body's block, normally or by unwinding.
// Expects: s: the enclosing scope, which outlives the guard.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
struct _ev_scope_join_guard {
    _ev_task_scope& s;
    ~_ev_scope_join_guard() noexcept { s.join_all_for_unwind(); }
};

// The name of the current task, which every PANIC records at the point it is
// raised (Constitution I.M.ii(b)). The definition needs `Task` complete, so it
// is in EV_helpers.hpp, with its contract. The kernel's own classes raise
// before that file is read, so the function is declared here.
class String;
inline _ev_unique<String> _ev_current_thread_name();
