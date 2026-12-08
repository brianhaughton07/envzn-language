// EV_programpath_native.c — see EV_programpath_native.h.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT

#if defined(__linux__)
#define _DEFAULT_SOURCE                     // realpath and readlink under -std=c11
#endif

#include "EV_programpath_native.h"
#include "EV_memory.h"                      // ev_malloc

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

// What the OS calls this process's executable, into `raw`; 0 on success.
//
// Does:    asks the OS for this process's executable path.
// When:    ev_program_path, before the path is resolved.
// Expects: raw, size: the buffer the path goes into.
// Returns: 0 with `raw` NUL-terminated, or -1.
// Frees:   nothing.
// Fails:   -1 when the OS cannot say, or on a platform that is neither macOS nor Linux.
// Panics:  never.
static int ev_program_path__raw(char *raw, size_t size) {
#if defined(__APPLE__)
    uint32_t capacity = (uint32_t)size;
    return _NSGetExecutablePath(raw, &capacity) == 0 ? 0 : -1;
#elif defined(__linux__)
    ssize_t n = readlink("/proc/self/exe", raw, size - 1);
    if (n < 0) return -1;
    raw[n] = '\0';
    return 0;
#else
    (void)raw;
    (void)size;
    return -1;
#endif
}

/* The contract is in EV_programpath_native.h. */
char* ev_program_path(void) {
    char raw[PATH_MAX];
    if (ev_program_path__raw(raw, sizeof raw) != 0) return NULL;
    // _NSGetExecutablePath may answer with a relative or symlinked path;
    // realpath settles both. Should it fail, the raw answer is still the file.
    char resolved[PATH_MAX];
    const char *path = realpath(raw, resolved) != NULL ? resolved : raw;
    size_t length = strlen(path);
    char *out = (char *)ev_malloc(length + 1, 1);
    memcpy(out, path, length + 1);
    return out;
}
