/* programPathOracle.c — EV_programpath_native.c: the running executable's own path.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * What is pinned: ev_program_path names THIS executable — an absolute path, with no
 * symlink left in it, to a file that exists and can be run, whose last component is the
 * name this process was started under — and two calls agree. The OS-refusal path (NULL)
 * cannot be reached from a running process on macOS or Linux, so it is not exercised.
 */
#include <libgen.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "EV_memory.h"
#include "EV_programpath_native.h"
#include "ev_oracle.h"

int main(int argc, char **argv) {
    (void)argc;
    char *p = ev_program_path();
    EV_CHECK(p != NULL, "the OS names the executable");
    if (p == NULL) {
        return ev_oracle_finish("programPathOracle");
    }
    EV_CHECK(p[0] == '/', "the path is absolute: %s", p);
    EV_CHECK(access(p, X_OK) == 0, "the path names a file this process can run: %s", p);
    char resolved[PATH_MAX];
    EV_CHECK(realpath(p, resolved) != NULL && strcmp(resolved, p) == 0, "the path has no symlink left in it: %s", p);

    char self[PATH_MAX];
    snprintf(self, sizeof self, "%s", argv[0]);
    char mine[PATH_MAX];
    snprintf(mine, sizeof mine, "%s", p);
    EV_CHECK(strcmp(basename(mine), basename(self)) == 0, "the path ends in this program's name: %s vs %s", p, argv[0]);

    char *q = ev_program_path();
    EV_CHECK(q != NULL && strcmp(p, q) == 0, "two calls agree");
    ev_free(q);
    ev_free(p);
    return ev_oracle_finish("programPathOracle");
}
