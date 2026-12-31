// ENVZN.hpp — the kernel's top-level header.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// A module includes "ENVZN.hpp" once and gets the whole kernel inside
// `namespace ENVZN`. This file only orders the pieces; each piece documents
// itself. It declares no function of its own beyond two early declarations.
//
// Layout, in order of inclusion:
//   1. The standard-library and POSIX headers, outside the namespace.
//   2. The native C headers, at global scope, so their symbols keep C linkage.
//   3. namespace ENVZN {
//   4. The floor: hand-written types and helpers that depend on no kernel class.
//        EV_binary.hpp        the `binary` octet
//        EV_numeric.hpp       checked arithmetic and the numeric helpers
//        EV_concurrency.hpp   threads and locks
//        EV_handles.hpp       the control block and the handle templates
//                             (`_ev_unique<T>`, `_ev_weak<T>`, `make_ev_unique`)
//        EV_task_native.hpp   the current task, and the task scope
//        EV_status.hpp        `_EvStatus` and the STATUS factories
//        EV_tuple.hpp         `_EvTuple`, for a multi-value RETURNS
//        EV_format.hpp        the standard-error writers
//        EV_snapshot.hpp, EV_shadowstack.hpp   the -debug aids
//        EV_hash.hpp          `ev_hash_combine`
//        EV_unsafe.hpp        `_UnsafeHandle<T>`
//   5. EV_kernel_includes.hpp: generated. It includes one header per kernel
//      class, in dependency order.
//   6. The tail: EV_helpers.hpp, the helpers that need the kernel classes
//      complete.
//   7. } // namespace ENVZN
//
// To add a kernel class, put `<Name>.ev` in `kernel/src/`. The compiler
// generates its header and the list in step 5 on the next build; this file
// does not change.
//
// To add hand-written runtime code, extend or add a floor or tail header. Any
// identifier here that a developer's own name could collide with starts
// with `_`.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <system_error>   // _ev_thread's spawn failure (EV_concurrency.hpp)
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>
// POSIX process and file-descriptor primitives, here so the kernel's emitted
// class headers can rely on them.
#include <sys/wait.h>
#include <unistd.h>

// Generated with the kernel: the system C headers named in the `foreign` block
// of ENVZN.json, the FOREIGN BIND CONSTANT definitions (which the header places
// inside `namespace ENVZN` itself), and the structs that cross the C boundary.
// Included at global scope because system headers must not be read inside a
// namespace.
#include "EV_foreign.hpp"

// Float bit reinterprets and the host byte-order probe, behind FloatConverter,
// NumberConverter and ByteOrderCodec.
#include "EV_convert_native.hpp"

// The pthread mutex and condition variable behind UNSAFE.MUTEX / UNSAFE.CONDVAR
// (Mutex.ev, ThreadCondition.ev), and the scope guard a SYNCHRONIZED block uses.
#include "EV_unsafe_concurrency_native.hpp"

// C11 atomics behind the AtomicX classes.
#include "EV_atomic_native.hpp"

// The four control-block operations, as C symbols. It is included here so
// every kernel build also parses it as C++, which checks that the declarations
// stay usable from both languages; the .c file checks them against the
// definitions.
#include "EV_ctrl_native.hpp"

// OS entropy, behind CasualRandom (its seed) and SecureRandom (every draw).
#include "EV_random_native.hpp"

// The process's SipHash key, seeded once from ev_random_u64. It must follow
// EV_random_native.hpp.
#include "EV_siphash_native.hpp"

// The monotonic nanosecond clock, behind MeasuringTimer.
#include "EV_timer_native.hpp"

// The deep-copy counter, behind System->cloneCount(). It must precede
// EV_handles.hpp below, which increments `::ev_clone_counter` from inside
// `_ev_duplicate` under -DEV_COUNT_CLONES: the counter is C at global scope,
// and the code that increments it is inside `namespace ENVZN`.
#include "EV_clonecount_native.hpp"

// `_ev_forever<T>`: storage that lives until the process ends, so no static
// registers a destructor that would run while a thread still reads it (gh #752).
// It opens namespace ENVZN itself, and it precedes EV_debug_borrow.hpp, which
// uses it; every emitted static and singleton is written in it.
#include "EV_forever.hpp"

// The -debug run-time borrow table. Header-only and inline: a build that
// creates no `ENVZN::_debug_borrow::Guard` instantiates none of it.
#include "EV_debug_borrow.hpp"

// The substring-search accelerator behind StringView.find's long-haystack fast
// path. StringView.find keeps a complete search of its own, in Envzn.
#include "EV_strfind_native.h"

// The first byte in, or not in, a small set, behind ByteBufferView.find_first_of /
// find_first_not_of. Json binds it too (ByteScanner.ev), so it is a published
// contract between the kernel and Json: see the header.
#include "EV_bytescan.h"

// The shell-out behind Process.run: fork, execvp, drain both pipes, waitpid.
#include "EV_process_native.hpp"

// The running program's own executable path, from the OS, behind
// System->programPath().
#include "EV_programpath_native.h"

// The type descriptor every object's first field points at, and `ev_is`, the
// IS-A question asked of it.
#include "EV_type.h"

// Generated on every build: the build's version, git description and build
// number, as `namespace _buildinfo` constants and as the `ev_buildinfo_*`
// accessors BuildInfo.ev binds. It is at global scope, before
// `namespace ENVZN`, so the accessors are visible to BuildInfo's methods.
#include "EV_buildinfo_data.hpp"

// A note on primitive names: the compiler writes every Envzn primitive under
// its C name (`int32` is `int32_t`, `boolean` is `bool`, `byte` is `uint8_t`),
// and the hand-written headers here use those names directly. <cstdint>, above,
// provides them.

// The wrapping operators `&+ &- &*` (ev_wrap{add,sub,mul}_<t>), the explicit
// escape from the overflow-PANIC default (Constitution I.F.ii(a.iv)), and float
// `%`. Both are C, header-inline, at global scope; the compiler calls them
// unqualified.
#include "EV_wraparith_native.h"
#include "EV_floatmod_native.h"

// The mixed-sign comparisons, `ev_intsign_{eq,ne,lt,le,gt,ge}_{wide,su,us}`,
// and the declarations of the checked mixed-sign arithmetic in
// EV_intsign_native.c. Global scope, like EV_wraparith_native.h and for the
// same reason: a comparison cannot fail, so nothing here raises, and the
// compiler calls these unqualified. This include must come before
// EV_intsign.hpp's (inside namespace ENVZN, below). That file includes this
// header again, and arriving here first makes the inner include do nothing, so
// the comparisons stay at global scope. In the other order this header would be
// read inside namespace ENVZN and the unqualified calls would not compile.
#include "EV_intsign_native.h"

// The storage floor: two stateless functions that size and free bytes. Global
// scope, like the other native headers, so `ev_buf_*` keep C linkage.
#include "EV_buf.h"

// The array substrate (`EvArr`, `EvNdArr`, `EvElem`, `ev_arr_*`) that
// NativeArray.ev and NativeNdArray.ev bind.
#include "EV_arr.h"

// C strings into and out of a byte array, and the writer the uncaught-error
// report uses.
#include "EV_cstr.h"

// The STATUS block's C layout and its two C writers: errno into a FAILURE, and
// a String's characters into the inline message.
#include "EV_status_native.h"

// The wall clock, behind DateTime.ev's one FOREIGN BIND, ev_time_now_ms. The
// calendar split and join are Envzn (Calendar.ev).
#include "EV_time_native.h"

// The filesystem, behind every FOREIGN BIND of Path.ev and System.ev's
// ev_env_is_set. Path.makeDir walks its parents in Envzn over `ev_fs_make_dir`,
// one mkdir at a time.
#include "EV_fs_native.h"

// The call-frame shadow stack behind STACKTRACE. EV_shadowstack.hpp, below, is
// the scope guard over it.
#include "EV_shadow.h"

// The SNAPSHOT line formatters: the FOREIGN BINDs behind the kernel's DebugDump.
#include "EV_snap.h"

// EV_arr.h's byte ceiling is a C macro. It is withdrawn here so it does not
// reach every module that includes this file; EV_arr.c keeps its own.
#undef EV_ARR_MAX_BYTES

// The UTF-8 decode and encode behind UTFCodec (the kernel's own engine,
// EV_utf_simd.c). Its header names standard integer types only; the engine's
// header stays in the .c files.
#include "EV_utf_native.h"

// The runtime's one allocator. Global scope, because code that frees a native
// function's owned result calls `ev_free(...)` unqualified.
#include "EV_memory.h"

// The stack floor, ev_stack_main_enter (called by a program's `main`) and
// ev_thread_start (called by `_ev_thread`). Global scope: its `_Thread_local`
// and `extern "C"` must not be read inside namespace ENVZN.
#include "EV_stack_checker.h"

// The stop state: the stopping flag, the first reason, the live kernel-thread
// count, the stop deadline and the drop depth (graceful-exit design, P2-P8).
// C linkage, so it is at global scope; EV_handles.hpp and EV_task_native.hpp
// call it as `::ev_*`.
#include "EV_stop.h"

namespace ENVZN {

// The `binary` octet. First inside the namespace, ahead of every floor header:
// it is a scalar type with no dependencies of its own, and anything below may
// name it (the byte containers store `binary[]`).
#include "EV_binary.hpp"

// The floor: runtime code that depends on no kernel class.
#include "EV_numeric.hpp"

// The checked octet offset (`binary r = b + n`, `b - n`, `n - b`). Inside the
// namespace, unlike EV_wraparith_native.h, because it raises through
// `_ev_math_throw`, which EV_numeric.hpp has just declared.
#include "EV_octetarith_native.h"

// The raise shim over EV_chararith_native.c's checked char offset
// (Constitution I.D.i(b.ii)).
#include "EV_chararith.hpp"

// The raise shim over EV_intsign_native.c's checked mixed-sign `+ - *`: compute
// in a form wide enough to be exact, then range-check into the destination and
// raise. Inside the namespace, like the two above, because it raises through
// `_ev_math_throw`. It relies on the global include of EV_intsign_native.h
// above: see the note there.
#include "EV_intsign.hpp"

#include "EV_concurrency.hpp"
#include "EV_handles.hpp"

// ── two abort primitives, declared early ─────────────────────────────────────
// An `UNREACHABLE!` and a failed bounds check use these two, and code in the
// headers just below needs them before EV_format.hpp and EV_status.hpp declare
// them again. Both are defined in EV_helpers.hpp, and their contracts are with
// those definitions. The signatures depend on nothing, and the later
// declarations are legal redeclarations.
inline void _ev_eputs(const char* s);
[[noreturn]] void _ev_assert_abort();

// The task substrate: the thread-local "current task" that the `currentTask`
// identifier reads, and `_ev_task_scope`, which holds the threads a CONCURRENT
// block starts. It precedes EV_kernel_includes.hpp, whose Task class reads the
// thread-local.
#include "EV_task_native.hpp"
#include "EV_status.hpp"

// `_EvTuple`, the value a multi-value RETURNS returns. A template with no
// kernel-type dependencies, placed here so the kernel classes below, which
// return such tuples, see it complete.
#include "EV_tuple.hpp"
#include "EV_format.hpp"

// SNAPSHOT rendering. After EV_format.hpp, so the stream operator for a String
// is visible to its compile-time test. Used only by code built with `-debug`.
#include "EV_snapshot.hpp"

// STACKTRACE: the scope guard over the C shadow stack (EV_shadow.h, included
// above). Used only by code built with `-debug`.
#include "EV_shadowstack.hpp"
#include "EV_hash.hpp"

// `_UnsafeHandle<T>`, the run-time type of the UNSAFE primitives. Declarations
// only: the bodies of `operator->()` and `get()` are in EV_helpers.hpp, where
// EmptyHandleError is a complete type.
#include "EV_unsafe.hpp"

// Generated: one include per kernel class, in dependency order. Adding a
// kernel class is adding its `.ev` file; this list is regenerated with the new
// entry in its place.
#include "EV_kernel_includes.hpp"

// The tail: helpers whose bodies need String and the kernel classes complete.
#include "EV_helpers.hpp"

} // namespace ENVZN
