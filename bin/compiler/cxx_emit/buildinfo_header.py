# compiler/cxx_emit/buildinfo_header.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The C/C++ text of a build-provenance header pair: the `.hpp` of declarations and
the `.c` of per-build values. Rendering only — driver/buildinfo.write_buildinfo_header
writes the files. The provenance is the driver's; the text is the emitter's."""

from __future__ import annotations


def render_buildinfo_header_pair(component, data, *, accessors=False) -> tuple[str, str]:
    """Does:    renders the text of a build-provenance pair: a `.hpp` of declarations and a
             `.c` holding every value that changes per build.
    When:    driver/buildinfo.write_buildinfo_header, which writes the two files.
    Expects: component: the component's name (unused in the text; `data["component"]`
             supplies it). data: the provenance dict, with `version`, `component`,
             `builtAt`, the source revision (`describe`, `commit`, `branch`, `dirty`) and
             `build["counter"]`. accessors: also emit the `extern "C"` accessors.
    Returns: (header_text, source_text). Without accessors the header holds only the
             banner and `#pragma once`.
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError when `data` lacks one of the keys above.

    **Why a pair, and not one header.** The values here — build
    counter, timestamp, source revision — change on EVERY build by design. They used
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
        """Does:    spells a value as a C string literal, escaping backslashes and quotes.
        When:    filling each `EV_BI_*` string constant of the `.c`.
        Expects: s: any value; it is passed through str().
        Returns: the quoted literal.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
            """Does:    spells the header declaration of one string accessor.
            When:    building the header's `extern "C"` block, once per string accessor.
            Expects: fn: the accessor's C name.
            Returns: `int64_t fn(void* buf, int64_t cap);`, indented two spaces.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return f"  int64_t {fn}(void* buf, int64_t cap);"

        def fill_def(fn, const):
            """Does:    spells the `.c` definition of one string accessor, which copies its
                     constant into the caller's buffer.
            When:    building the `.c`'s accessor bodies, once per string accessor.
            Expects: fn: the accessor's C name. const: the `EV_BI_*` constant it reads.
            Returns: a one-line C function that copies at most `cap` bytes, stopping at the
                     terminator, and returns the bytes written; no terminator is written.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            # int64_t, not int: `cap` is a buffer CAPACITY and the return a
            # bytes-written COUNT, both int64 on the Envzn side since a value
            # array's element count is int64.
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
