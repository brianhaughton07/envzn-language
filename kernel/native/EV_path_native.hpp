// EV_path_native.hpp — filesystem-path native shims over std::filesystem.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Existence and type predicates, canonicalisation, tree removal, modification
// time and environment presence. Path.ev and System.ev bind the C forms of
// these in EV_fs_native.c; this file is the reference the native tests compare
// those against (kernel/tests/native_tests/ref_fs.cpp). It is not included by
// ENVZN.hpp.
//
// Every function is `extern "C" inline`, with no separate source file. The
// file expects <filesystem>, <string>, <cstdlib>, <cstring>, <cstdint> and
// <sys/stat.h> to be included before it.
//
// Every entry uses the `std::error_code` overloads, so no std::filesystem
// call throws; a failure is a sentinel return (0/false, -1, or nullptr).
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. Every `path` is
// NUL-terminated UTF-8 and never NULL.
#pragma once

// The owned-String return allocates with the runtime allocator: a block a
// kernel native hands out is freed by ev_free, never by libc's free.
#include "EV_memory.h"

// ── Existence / type predicates. They never fail; each returns 0 or 1.

// Does:    whether `path` names something, following symlinks.
// When:    the reference for ev_fs_exists.
// Expects: path: a path.
// Returns: 1 exists, 0 not.
// Frees:   nothing.
// Fails:   never; any error reads as 0.
// Panics:  never.
// C-EQUIVALENT (#117): ev_fs_exists in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int32_t ev_path_exists(const char* path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) ? 1 : 0;
}

// Does:    whether `path` is a directory, following symlinks.
// When:    the reference for ev_fs_is_directory.
// Expects: path: a path.
// Returns: 1 a directory, 0 not.
// Frees:   nothing.
// Fails:   never; any error reads as 0.
// Panics:  never.
// C-EQUIVALENT (#117): ev_fs_is_directory in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int32_t ev_path_is_directory(const char* path) {
    std::error_code ec;
    return std::filesystem::is_directory(path, ec) ? 1 : 0;
}

// Does:    whether `path` is a regular file, following symlinks.
// When:    the reference for ev_fs_is_regular_file.
// Expects: path: a path.
// Returns: 1 a regular file, 0 not.
// Frees:   nothing.
// Fails:   never; any error reads as 0.
// Panics:  never.
// C-EQUIVALENT (#117): ev_fs_is_regular_file in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int32_t ev_path_is_regular_file(const char* path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec) ? 1 : 0;
}

// ── Canonicalise an existing path.
//
// Does:    the absolute path of an existing path, symlinks and `..` resolved.
// When:    the reference for ev_fs_canonical.
// Expects: path: an existing path. "" resolves to the current directory.
// Returns: a NUL-terminated copy of the resolved path, or nullptr.
// Frees:   nothing. The caller frees the result with ev_free.
// Fails:   nullptr when the path cannot be resolved (missing, permission).
// Panics:  out of memory only.
// C-EQUIVALENT (#117): ev_fs_canonical in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline const char* ev_path_canonical(const char* path) {
    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::canonical(path, ec);
    if (ec) return nullptr;
    std::string s = resolved.string();
    char* out = static_cast<char*>(ev_malloc(s.size() + 1, 1));
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

// ── Remove the file or directory tree.
//
// Does:    removes a file, a symlink or a whole directory tree.
// When:    the reference for ev_fs_remove_all.
// Expects: path: a path.
// Returns: 0 removed, or nothing there; -1 failed.
// Frees:   nothing in memory; the files on disk.
// Fails:   -1, possibly after removing part of a tree.
// Panics:  never.
// C-EQUIVALENT (#117): ev_fs_remove_all in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int32_t ev_path_remove_all(const char* path) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    return ec ? -1 : 0;
}

// ── modification time — nanoseconds since the Unix epoch, -1 on failure ──────
//
// POSIX `stat(2)`, not `std::filesystem::last_write_time`. The latter returns a
// `file_time_type` on an unspecified clock, and converting that to an epoch value
// is not portable across standard libraries. `stat(2)` is three lines and exact,
// and `sys/stat.h` is already in the kernel's foreign-header list, so this adds
// no dependency.
//
// Deliberately the nanosecond field and not `st_mtime`. Whole seconds are too
// coarse for a build-staleness check: a source edited in the same second as the
// build that consumed it would read as "not newer", and the rebuild would be
// silently skipped. macOS spells the field `st_mtimespec`; POSIX.1-2008 (Linux)
// spells it `st_mtim`.
//
// A filesystem with 1-second granularity (HFS+, some network mounts) can still
// produce a tie that a strictly-newer comparison misses. APFS stores nanoseconds,
// so ties are effectively impossible there.
//
// int64 nanoseconds since the epoch saturates in the year 2262; no clamp is needed.
//
// Does:    the modification time, following symlinks.
// When:    the reference for ev_fs_mtime_ns.
// Expects: path: a path.
// Returns: nanoseconds since the Unix epoch, or -1.
// Frees:   nothing.
// Fails:   -1 when `path` cannot be read.
// Panics:  never.
// C-EQUIVALENT (#117): ev_fs_mtime_ns in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int64_t ev_path_mtime_ns(const char* path) {
    struct stat st;
    if (::stat(path, &st) != 0) return -1;
#if defined(__APPLE__)
    const struct timespec ts = st.st_mtimespec;
#else
    const struct timespec ts = st.st_mtim;
#endif
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL
         + static_cast<int64_t>(ts.tv_nsec);
}

// ── environment presence ─────────────────────────────────────────────────────
// C `getenv` overloads its return: NULL means "unset", "" means "set, and its
// value is the empty string". Those are different facts, and `System.getenv`'s
// contract is to tell them apart.
//
// A String is never EMPTY (Constitution I.D.vii(b)), so a NULL `char*` crossing
// the boundary becomes the present empty string, which would collapse the two.
// The presence bit therefore crosses the boundary on its own, as a boolean.
//
// Does:    whether environment variable `name` is set, even to "".
// When:    the reference for ev_env_is_set.
// Expects: name: a variable name.
// Returns: true set, false not.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// C-EQUIVALENT (#117): ev_env_is_set in EV_fs_native.c. Delete with the C++ backend at stage 10.
extern "C" inline bool ev_env_has(const char* name) {
    return std::getenv(name) != nullptr;
}
