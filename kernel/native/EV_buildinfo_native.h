/* EV_buildinfo_native.h — the build-provenance accessors BuildInfo.ev binds, declared in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The definitions are generated into build/EV_buildinfo_data.c on every build, because
 * their values change with every build. Their signatures do not, and the tool that reads C
 * signatures for FOREIGN BIND declarations (epm/tools/c_catalog.py) reads only native/, so
 * this header states them where that tool looks. Each declaration matches the generated
 * definition, type for type.
 *
 * The five text accessors copy at most `cap` bytes of their value into `buf`, with no NUL, and
 * return the count copied (BuildInfo.ev binds `buf` LOAD, so the count becomes the array's
 * length). dirty is 1 for a build from a modified working tree, else 0; counter is the build
 * number.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_BUILDINFO_NATIVE_H
#define EV_BUILDINFO_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    copies the build's version text into `buf`.
   When:    BuildInfo.version.
   Expects: buf: `cap` writable bytes.
   Returns: the count copied; no NUL.
   Frees:   nothing.
   Fails:   never; longer text is cut at `cap`.
   Panics:  never. */
int64_t ev_buildinfo_version(void *buf, int64_t cap);

/* Does:    copies the build's `git describe` into `buf`.
   When:    BuildInfo.gitDescribe.
   Expects: buf: `cap` writable bytes.
   Returns: the count copied; no NUL.
   Frees:   nothing.
   Fails:   never; longer text is cut at `cap`.
   Panics:  never. */
int64_t ev_buildinfo_describe(void *buf, int64_t cap);

/* Does:    copies the build's git commit hash into `buf`.
   When:    BuildInfo.commit.
   Expects: buf: `cap` writable bytes.
   Returns: the count copied; no NUL.
   Frees:   nothing.
   Fails:   never; longer text is cut at `cap`.
   Panics:  never. */
int64_t ev_buildinfo_commit(void *buf, int64_t cap);

/* Does:    copies the build's git branch into `buf`.
   When:    BuildInfo.branch.
   Expects: buf: `cap` writable bytes.
   Returns: the count copied; no NUL.
   Frees:   nothing.
   Fails:   never; longer text is cut at `cap`.
   Panics:  never. */
int64_t ev_buildinfo_branch(void *buf, int64_t cap);

/* Does:    copies the build's timestamp into `buf`.
   When:    BuildInfo.builtAt.
   Expects: buf: `cap` writable bytes.
   Returns: the count copied; no NUL.
   Frees:   nothing.
   Fails:   never; longer text is cut at `cap`.
   Panics:  never. */
int64_t ev_buildinfo_builtat(void *buf, int64_t cap);

/* Does:    whether the build came from a modified working tree.
   When:    BuildInfo.isDirty.
   Expects: nothing.
   Returns: 1 dirty, 0 clean.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int ev_buildinfo_dirty(void);

/* Does:    the build number.
   When:    BuildInfo.buildCounter.
   Expects: nothing.
   Returns: the counter.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
unsigned long long ev_buildinfo_counter(void);

#ifdef __cplusplus
}
#endif

#endif
