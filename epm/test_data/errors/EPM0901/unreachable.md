# EPM0901 — not reached by any case

**Site:** `epm/src/Main.ev`, `Main.start` — `System->programPath()` fails, so epm cannot find
its own executable (and from it, its toolchain).

**To reach it:** `ev_program_path` (`kernel/native/EV_programpath_native.c`) returns NULL, which
`System.programPath` (`kernel/src/System.ev`) turns into a FAILURE. That happens only when the
OS will not say where the executable is: on macOS, `_NSGetExecutablePath` refuses because the
path does not fit the `PATH_MAX` (1024-byte) buffer; on Linux, `readlink("/proc/self/exe")`
fails (no `/proc`).

**Why no case:** on macOS, a resolved path that `realpath` cannot settle is not a failure —
`ev_program_path` falls back to the unresolved path `_NSGetExecutablePath` gave. Its one
failure needs an executable path longer than `PATH_MAX`, which the corpus cannot set up
(not attempted). The Linux failure needs a system with no `/proc`.
