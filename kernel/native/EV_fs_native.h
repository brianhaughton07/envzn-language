/* EV_fs_native.h — filesystem paths and environment presence, in C (POSIX).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * What Path.ev and System.ev bind: stat / realpath / mkdir / opendir / nftw behind a small
 * surface. Seven of the functions have a counterpart in EV_path_native.hpp, under a different
 * name because those are `extern "C" inline`: a C function under the same name would be
 * merged with them at link, and one body would silently replace the other. The signatures
 * are the same.
 *
 *   ev_path_exists           ~ ev_fs_exists
 *   ev_path_is_directory     ~ ev_fs_is_directory
 *   ev_path_is_regular_file  ~ ev_fs_is_regular_file
 *   ev_path_canonical        ~ ev_fs_canonical
 *   ev_path_mtime_ns         ~ ev_fs_mtime_ns
 *   ev_path_remove_all       ~ ev_fs_remove_all
 *   ev_env_has               ~ ev_env_is_set
 *
 * Each pair returns the same result, value for value and byte for byte
 * (kernel/tests/native_tests/fsOracle.c compares the two), with one deliberate difference:
 * ev_fs_canonical("") returns NULL, where ev_path_canonical("") resolves to the current
 * directory.
 *
 * ev_fs_make_dir and the directory reader (ev_fs_dir_*) are the single steps Path.makeDir
 * and Path.listFiles loop over in Envzn. Their native test is fsDirOracle.c.
 *
 * The two string returns are allocated with ev_malloc and freed by the caller with ev_free.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. Every `path` is NUL-terminated
 * UTF-8 and never NULL.
 */
#ifndef EV_FS_NATIVE_H
#define EV_FS_NATIVE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    whether `path` names something, following symlinks.
   When:    Path.exists.
   Expects: path: a path.
   Returns: 1 exists, 0 not; a dangling symlink does not exist.
   Frees:   nothing.
   Fails:   never; any error reads as 0.
   Panics:  never. */
int32_t ev_fs_exists(const char *path);

/* Does:    whether `path` is a directory, following symlinks.
   When:    Path.isDirectory.
   Expects: path: a path.
   Returns: 1 a directory, 0 not.
   Frees:   nothing.
   Fails:   never; any error reads as 0.
   Panics:  never. */
int32_t ev_fs_is_directory(const char *path);

/* Does:    whether `path` is a regular file, following symlinks.
   When:    Path.isFile.
   Expects: path: a path.
   Returns: 1 a regular file, 0 not.
   Frees:   nothing.
   Fails:   never; any error reads as 0.
   Panics:  never. */
int32_t ev_fs_is_regular_file(const char *path);

/* Does:    the absolute path of an existing path, symlinks and `..` resolved.
   When:    Path.resolve.
   Expects: path: an existing path.
   Returns: the resolved path, or NULL.
   Frees:   nothing. The caller frees the result with ev_free.
   Fails:   NULL for a missing path or "" (the deliberate difference above).
   Panics:  out of memory only. */
const char *ev_fs_canonical(const char *path);

/* The directory reader. open returns a handle (ev_malloc'd, holding the DIR*), or NULL
   when the path is not a readable directory (a file, missing, ""). next advances to the
   following entry, skipping "." and "..": 1 for an entry, 0 at the end (and on every call
   after it), -1 on a read error. name is the current entry's name, valid only after next
   returned 1 and NULL otherwise. It is borrowed: it points into the reader and lasts until
   the next next or close, so the caller copies it (the binding is `RETURNS String`, which
   does). close releases the handle; close(NULL) does nothing. */

/* Does:    opens directory `path` for reading, one entry at a time.
   When:    DirectoryReader.open (Path.listFiles), before the loop.
   Expects: path: a path.
   Returns: the reader's handle, or NULL.
   Frees:   nothing. The caller closes it with ev_fs_dir_close.
   Fails:   NULL when `path` is not a readable directory (a file, missing, "").
   Panics:  out of memory only. */
void *ev_fs_dir_open(const char *path);

/* Does:    advances to the next entry, skipping "." and "..".
   When:    each step of the directory listing's loop.
   Expects: handle: an open reader.
   Returns: 1 an entry, 0 the end (and every call after), -1 a read error.
   Frees:   nothing.
   Fails:   -1 on a read error.
   Panics:  never. */
int32_t ev_fs_dir_next(void *handle);

/* Does:    the current entry's name, borrowed from the reader.
   When:    after ev_fs_dir_next returned 1; copy it before the next call.
   Expects: handle: an open reader.
   Returns: the name, or NULL before the first entry and after the end.
   Frees:   nothing; it lasts until the next next or close.
   Fails:   never.
   Panics:  never. */
const char *ev_fs_dir_name(void *handle);

/* Does:    closes a directory reader.
   When:    after the directory listing's loop.
   Expects: handle: a reader from ev_fs_dir_open, or NULL.
   Returns: nothing.
   Frees:   the reader and its handle.
   Fails:   never; NULL does nothing.
   Panics:  never. */
void ev_fs_dir_close(void *handle);

/* Path.makeDir walks the parents; a racing creator's directory counts as made.

   Does:    creates directory `path`: one mkdir, the last component only.
   When:    each step of Path.makeDir.
   Expects: path: a path whose parent exists.
   Returns: 0 made or already a directory, 1 a non-directory is in the way, -1 failed.
   Frees:   nothing.
   Fails:   -1: a missing parent, a path through a file, or "". Creates nothing.
   Panics:  never. */
int32_t ev_fs_make_dir(const char *path);

/* Does:    the modification time, following symlinks.
   When:    Path.modifiedAt.
   Expects: path: a path.
   Returns: nanoseconds since the Unix epoch, or -1.
   Frees:   nothing.
   Fails:   -1 when `path` cannot be read.
   Panics:  never. */
int64_t ev_fs_mtime_ns(const char *path);

/* Does:    removes a file, a symlink (never followed) or a whole directory tree.
   When:    Path.remove.
   Expects: path: a path.
   Returns: 0 removed, or nothing there ("" too); -1 failed.
   Frees:   nothing in memory; the files on disk.
   Fails:   -1, possibly after removing part of a tree.
   Panics:  never. */
int32_t ev_fs_remove_all(const char *path);

/* Does:    whether environment variable `name` is set, even to "".
   When:    System.getenv, telling unset from set-to-empty.
   Expects: name: a variable name.
   Returns: true set, false not.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
bool ev_env_is_set(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* EV_FS_NATIVE_H */
