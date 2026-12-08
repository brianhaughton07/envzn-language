// EV_programpath_native.h — the running program's own executable path, as the
// operating system reports it, behind `System->programPath()` (bodies in
// EV_programpath_native.c). Written as C, part of the kernel's C floor.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Why not argv[0]: an Envzn program does not receive argv, and argv[0] is not
// reliable anyway: a shell passes whatever the user typed, often a bare name
// found on PATH. The OS knows the real file: macOS through _NSGetExecutablePath,
// Linux through /proc/self/exe. The result is made absolute and free of symlinks.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Does:    the running executable's absolute path, symlinks resolved.
// When:    System.programPath.
// Expects: nothing.
// Returns: the path, or NULL; unresolved when realpath fails.
// Frees:   nothing. The caller frees the path with ev_free.
// Fails:   NULL when the OS cannot say (or not macOS / Linux).
// Panics:  out of memory only.
char* ev_program_path(void);

#ifdef __cplusplus
}
#endif
