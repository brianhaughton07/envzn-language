# compiler/cxx_emit/buildinfo_header.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The C/C++ text of a build-provenance header pair: the `.hpp` of declarations and
the `.c` of per-build values. Rendering only — driver/buildinfo.write_buildinfo_header
writes the files. Split out of compiler/buildinfo.py in Phase 3 of 11 of the
compiler stage restructure (experiment E3): the provenance is the driver's, the
text is the emitter's."""

from __future__ import annotations


def render_buildinfo_header_pair(component, data, *, accessors=False) -> tuple[str, str]:
    """Return (header_text, source_text) for `component`'s provenance `data`.

    **Why a pair, and not one header (2026-09-03).** The values here — build
    counter, timestamp, git describe — change on EVERY build by design. They used
    to be ``inline constexpr`` in a header that ``ENVZN.hpp`` includes, which every
    translation unit in the repo includes. So a value engineered to change every
    build sat in every TU's token stream, and every object in the workspace was
    legitimately stale after any build. Splitting it puts the churn in ONE object
    instead of all of them.

    The ``extern "C"`` accessor names and signatures (emitted when ``accessors`` is
    set) are what ``kernel/src/BuildInfo.ev``'s FOREIGN BINDs bind to. The header
    stays namespace-safe (no ``#include``; built-in types only) and is #included
    at GLOBAL scope before ``namespace ENVZN``. The ``// AUTO-GENERATED`` first
    line marks both files emitted, so ``make clean kernel`` and ``golden_normalize``
    treat them accordingly."""
    g = data["git"]

    def cstr(s):
        return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'

    # ── the header: DECLARATIONS only. No values, so its bytes change only
    # when the accessor SURFACE changes — i.e. almost never.
    decl = [
        "// AUTO-GENERATED — build provenance (declarations). Do not edit.",
        "#pragma once",
        "",
    ]
    # ── the .c: every value that varies per build lives here, compiled into
    # ONE object. int64_t/`cap` mirror the old inline shims exactly.
    defn = [
        "/* AUTO-GENERATED — build provenance (definitions). Do not edit;",
        "   regenerated every build. Split from the header so a per-build value",
        "   does not sit in every translation unit. */",
        "#include <stdint.h>",
        "",
        f"static const char* const EV_BI_VERSION      = {cstr(data['version'])};",
        f"static const char* const EV_BI_COMPONENT    = {cstr(data['component'])};",
        f"static const char* const EV_BI_GIT_DESCRIBE = {cstr(g['describe'])};",
        f"static const char* const EV_BI_GIT_COMMIT   = {cstr(g['commit'])};",
        f"static const char* const EV_BI_GIT_BRANCH   = {cstr(g['branch'])};",
        f"static const int         EV_BI_DIRTY        = {1 if g['dirty'] else 0};",
        f"static const unsigned long long EV_BI_COUNTER = {data['build']['counter']}ULL;",
        f"static const char* const EV_BI_BUILT_AT     = {cstr(data['builtAt'])};",
        "",
    ]
    if accessors:

        def fill_decl(fn):
            return f"  int64_t {fn}(void* buf, int64_t cap);"

        def fill_def(fn, const):
            # int64_t, not int: `cap` is a buffer CAPACITY and the return a
            # bytes-written COUNT, both int64 on the Envzn side since a value
            # array's element count widened. (2026-08-25.)
            return (
                f"int64_t {fn}(void* buf, int64_t cap) {{ const char* s = {const}; "
                f"char* b = (char*)buf; int64_t i = 0; "
                f"while (s[i] && i < cap) {{ b[i] = s[i]; ++i; }} return i; }}"
            )

        decl += [
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            fill_decl("ev_buildinfo_version"),
            fill_decl("ev_buildinfo_describe"),
            fill_decl("ev_buildinfo_commit"),
            fill_decl("ev_buildinfo_branch"),
            fill_decl("ev_buildinfo_builtat"),
            "  int ev_buildinfo_dirty(void);",
            "  unsigned long long ev_buildinfo_counter(void);",
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
        ]
        defn += [
            fill_def("ev_buildinfo_version", "EV_BI_VERSION"),
            fill_def("ev_buildinfo_describe", "EV_BI_GIT_DESCRIBE"),
            fill_def("ev_buildinfo_commit", "EV_BI_GIT_COMMIT"),
            fill_def("ev_buildinfo_branch", "EV_BI_GIT_BRANCH"),
            fill_def("ev_buildinfo_builtat", "EV_BI_BUILT_AT"),
            "int ev_buildinfo_dirty(void) { return EV_BI_DIRTY; }",
            "unsigned long long ev_buildinfo_counter(void) { return EV_BI_COUNTER; }",
            "",
        ]
    return "\n".join(decl), "\n".join(defn)
