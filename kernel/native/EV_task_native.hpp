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
    // Does:    starts a thread that runs `body`, and records it in the scope.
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
        ::new (static_cast<void*>(static_cast<_ev_thread*>(_tasks.data) + _tasks.length))
            _ev_thread(std::forward<Body>(body));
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

// The name of the current task, which every PANIC records at the point it is
// raised (Constitution I.M.ii(b)). The definition needs `Task` complete, so it
// is in EV_helpers.hpp, with its contract. The kernel's own classes raise
// before that file is read, so the function is declared here.
class String;
inline _ev_unique<String> _ev_current_thread_name();
