// EV_concurrency.hpp — the structs behind the reserved concurrency types
// (`_cxxmutex`, `_cxxcondvar`, `_cxxatomic[T]`), and the kernel's thread type.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Each struct is a thin wrapper over a standard-library synchronization
// primitive. It exposes the operations the kernel's `.ev` sources call as real
// member functions, named exactly as the Envzn side names them. A method call
// on one of these types in Envzn is therefore a plain member call here, and
// each operation has one home, this file, where a reader can find it.
//
// ENVZN.hpp includes this file inside `namespace ENVZN`; the system headers it
// needs (<mutex>, <thread> and the rest) are included there, above the
// namespace.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.

// `_cxxmutex` is `_cxx_mutex`: a `std::mutex` that cannot be copied or moved,
// matching the kernel `Mutex` contract. `_m` is public so `_cxx_condvar`, below,
// can wait on it.
//
// Does:    locks, unlocks, or tries to lock the mutex.
// When:    the kernel's Mutex methods of the same names.
// Expects: unlock: a mutex this thread holds. lock: one it does not hold.
// Returns: tryLock: true when it took the lock, false when it was busy.
// Frees:   nothing.
// Fails:   never reports; relocking from the same thread is undefined.
// Panics:  never.
// Applies to: lock, unlock, tryLock
struct _cxx_mutex {
    std::mutex _m;

    _cxx_mutex() = default;
    _cxx_mutex(const _cxx_mutex&)            = delete;
    _cxx_mutex& operator=(const _cxx_mutex&) = delete;

    void lock()    { _m.lock(); }
    void unlock()  { _m.unlock(); }
    bool tryLock() { return _m.try_lock(); }
};

// `_ev_thread`: an OS thread started through `ev_thread_start`, which gives it
// the configured stack size, a 64 KB guard, and a recorded stack floor
// (EV_stack_checker.h). It has the surface of `std::thread` (join, detach,
// joinable), which it stands in for because `std::thread` cannot set a stack
// size. EV_stack_checker.h is included at global scope by ENVZN.hpp, so it is
// not included again here, inside the namespace.
//
// Like `std::thread`, it can be moved and not copied, and destroying or
// assigning over one that is still joinable ends the program.
//
// Does:    starts a thread that runs a callable; join waits for it, detach lets it go.
// When:    each PARALLEL body of a CONCURRENT block (through `_ev_task_scope`).
// Expects: f: a callable taking no arguments, which the thread owns a copy of.
// Returns: joinable: true from a successful start until join or detach.
// Frees:   the copy of the callable, when the thread's body returns.
// Fails:   the constructor throws `std::system_error` (with pthread's code) when
//          the thread cannot start. A callable that lets anything escape ends
//          the program: nothing may unwind into the C frame below it.
// Panics:  out of memory only.
class _ev_thread {
    pthread_t _h{};
    bool      _joinable = false;
    template <class Fn> static void _trampoline(void* box) {
        Fn* fn = static_cast<Fn*>(box);
        try { (*fn)(); } catch (...) { delete fn; std::terminate(); }   // never unwind through C
        delete fn;
    }
public:
    _ev_thread() = default;
    template <class F> explicit _ev_thread(F&& f) {
        using Fn = std::decay_t<F>;
        Fn* box = new Fn(std::forward<F>(f));
        if (ev_thread_start(&_h, &_trampoline<Fn>, box) != 0) { delete box; throw std::system_error(errno, std::generic_category()); }
        _joinable = true;                                              // a failed start has thrown already, as std::thread does
    }
    _ev_thread(_ev_thread&& o) noexcept : _h(o._h), _joinable(o._joinable) { o._joinable = false; }
    _ev_thread& operator=(_ev_thread&& o) noexcept {
        if (_joinable) std::terminate();
        _h = o._h; _joinable = o._joinable; o._joinable = false; return *this;
    }
    _ev_thread(const _ev_thread&) = delete;
    ~_ev_thread() { if (_joinable) std::terminate(); }                 // the same contract as std::thread
    void join()   { ev_thread_join(_h);   _joinable = false; }
    void detach() { ev_thread_detach(_h); _joinable = false; }
    bool joinable() const noexcept { return _joinable; }
};

// `_cxxcondvar` is `_cxx_condvar`: a `std::condition_variable` that cannot be
// copied or moved. `wait` and `waitFor` take the partner `_cxx_mutex` the
// caller already holds: they adopt it, wait, then release the lock object
// without unlocking, so the caller is still the lock's owner afterwards.
//
// Does:    waits for a notification, or wakes one or all waiting threads.
// When:    the kernel's condition-variable methods of the same names.
// Expects: wait, waitFor: m: a mutex this thread holds. millis: the timeout.
// Returns: waitFor: true when notified, false on timeout. The mutex is held again.
// Frees:   nothing.
// Fails:   never reports; a wait may wake spuriously, so recheck the condition.
// Panics:  never.
// Applies to: notifyOne, notifyAll, wait, waitFor
struct _cxx_condvar {
    std::condition_variable _cv;

    _cxx_condvar() = default;
    _cxx_condvar(const _cxx_condvar&)            = delete;
    _cxx_condvar& operator=(const _cxx_condvar&) = delete;

    void notifyOne() { _cv.notify_one(); }
    void notifyAll() { _cv.notify_all(); }

    void wait(_cxx_mutex& m) {
        std::unique_lock<std::mutex> lk(m._m, std::adopt_lock);
        _cv.wait(lk);
        lk.release();
    }

    bool waitFor(_cxx_mutex& m, int64_t millis) {
        std::unique_lock<std::mutex> lk(m._m, std::adopt_lock);
        auto st = _cv.wait_for(lk, std::chrono::milliseconds(millis));
        lk.release();
        return st == std::cv_status::no_timeout;
    }
};

// `_cxxatomic[T]` is `_cxx_atomic<T>`: a `std::atomic<T>` that cannot be
// copied. `load` is a `const` member and `store` and `compareExchange` are
// not, as on `std::atomic`. `compareExchange` takes `expected` by value, so
// the value `compare_exchange_strong` writes back stays local and never
// reaches the caller.
//
// Does:    atomically reads, writes, or compares and swaps the value.
// When:    the kernel's Atomic[T] methods of the same names.
// Expects: v: the value to store. expected, desired: the compare and the swap.
// Returns: load: the value. compareExchange: true when it swapped.
// Frees:   nothing.
// Fails:   compareExchange returns false when the value was not `expected`.
// Panics:  never.
// Applies to: load, store, compareExchange
template <class T>
struct _cxx_atomic {
    std::atomic<T> _a;

    _cxx_atomic() = default;
    _cxx_atomic(const _cxx_atomic&)            = delete;
    _cxx_atomic& operator=(const _cxx_atomic&) = delete;

    T    load() const { return _a.load(); }
    void store(T v)   { _a.store(v); }
    bool compareExchange(T expected, T desired) {
        return _a.compare_exchange_strong(expected, desired);
    }
};
