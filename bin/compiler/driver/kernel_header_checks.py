# compiler/driver/kernel_header_checks.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Checks the driver runs over the kernel's emitted headers once they are on disk. They
report diagnostics, so they cannot live in the emitter. Moved out of compiler/kernel_glue.py
in Phase 3 of 11 of the compiler stage restructure."""

from __future__ import annotations

from pathlib import Path
import re

from compiler.cxx_emit.kernel_headers import _convert_nodes_in


def _check_emitted_conversion_order(program, out_dir: Path, order) -> None:
    """E9039 — a CONVERSIONS host emitted BEFORE one whose operator it calls.

    EVIDENCE IS THE EMITTED TEXT, not the type graph. Three earlier attempts at
    this check reasoned from types and all of them were wrong, because
    `hosts_by_target` is an over-approximation: it lists every host DECLARING an
    operator that returns T, while a use site resolves exactly one of them by the
    (source, target) PAIR. Reporting at the dropped edge gave 29 false alarms on
    a kernel that builds; reporting "some host producing T is later" gave 3; and
    excluding self-production silenced the real regression, because
    `NumberConversions` both produces `String` AND calls `NumberConverter` for it.
    The emitted header settles it — `NumberConverter::_cv_into__int64__String`
    names the host outright.

    Why it matters: the sort DROPS an edge that would close a cycle, and the
    comment said the caller then "keeps its raw Convert call". `Convert` was
    DELETED on 2026-06-07. There is no fallback, so a dropped edge now emits a
    host after its caller and clang fails with "use of undeclared identifier" in
    a file the developer never touched. (2026-08-25.)"""
    from compiler.common import ces

    if ces._ces is None:
        return
    pos = {stem: i for i, stem in enumerate(order)}
    conv_by_stem = {
        f"EV_{cv.name.lower()}": cv for cv in (getattr(program, "conversions", None) or [])
    }
    ref = re.compile(r"\b([A-Z][A-Za-z0-9_]*)::_cv_[A-Za-z0-9_]*")
    for stem, cv in conv_by_stem.items():
        me = pos.get(stem)
        if me is None:
            continue
        path = out_dir / f"{stem}.hpp"
        try:
            text = path.read_text()
        except OSError:
            continue
        for host in sorted({m.group(1) for m in ref.finditer(text)}):
            hstem = f"EV_{host.lower()}"
            hp = pos.get(hstem)
            if hstem == stem or hp is None or hp <= me:
                continue
            # The span: any conversion in this host's operators is the offending
            # construct — the caret belongs on an `x AS T` the developer can move.
            nodes: list = []
            for op in cv.operators:
                nodes += _convert_nodes_in(op)
            if nodes:
                n = nodes[0]
                ces._ces.report_error(
                    9039,
                    ces.file_of(cv) or ces.file_of(n),
                    getattr(n, "line", 0) or 0,
                    getattr(n, "col", 0) or 0,
                    stop_compilation=False,
                    at=n,
                    detail=(
                        f"`{cv.name}` is emitted before `{host}`, whose "
                        f"`_cv_*` operator it calls — the call site below "
                        f"cannot see it yet. Bind the primitive directly "
                        f"(FOREIGN BIND) rather than routing through a host."
                    ),
                )
            else:
                ces._ces.report_error(
                    9039,
                    ces.file_of(cv),
                    0,
                    0,
                    stop_compilation=False,
                    detail=(
                        f"`{cv.name}` is emitted before `{host}`, whose `_cv_*` operator it calls."
                    ),
                )
            return


# DEAD-CANDIDATE 2026-10-05 — `_report_conversion_cycle`, no caller: the
# conversion-order check in this file reports through its own path. Moved here
# from kernel_glue.py (Phase 6 of 11, E26) as a comment; remove after a clean
# full-suite run.
#     def _report_conversion_cycle(owner_decl, owner_nodes, target: str,
#                                  host: str) -> None:
#         """E9039 — a conversion whose host cannot be ordered before its caller.
#
#         REUSES `emit:unlowerable-construct` rather than carrying a dedicated code, on
#         the precedent `verify/driver.ShapeMismatchError` already set for the identical
#         situation: "an unbridgeable shape IS an unlowerable construct, so it reuses
#         that already-covered code rather than a dedicated one (which would grow the
#         battery-coverage allowlist ratchet for a code UNREACHABLE from source)."
#         This is that case exactly — the condition arises only on the KERNEL emit path,
#         which no `compiler-battery` invoke mode reaches, so a dedicated code could
#         never be covered and would sit in the allowlist forever. The specifics that a
#         dedicated code would have carried live in `detail` instead. (2026-08-25.)
#
#         THE FAILURE THIS REPLACES. The sort DROPS such an edge and carries on. The
#         comment said the caller then "keeps its raw Convert call" — but the `Convert`
#         god-singleton was DELETED on 2026-06-07, so there is no fallback left. What
#         actually happens now is that the host is emitted AFTER the code calling it and
#         clang rejects the generated C++ with "use of undeclared identifier", pointing
#         at a FILE THE DEVELOPER NEVER EDITED. Measured 2026-08-25: adding
#         `targetLength AS int64` to DynamicString closed
#         NumberConverter -> DynamicString -> PrimitiveConversions -> NumberConversions,
#         which silently dropped the NumberConversions -> NumberConverter edge and broke
#         the kernel build five files away from the change.
#
#         Reported at the conversion use-site, so the caret lands on the `x AS T` that
#         cannot be ordered — the one thing the developer can actually change."""
#         from compiler.common import ces
#         if ces._ces is None:
#             return
#         for n in owner_nodes:
#             tgt = getattr(getattr(n, "target", None), "name", None)
#             if tgt != target:
#                 continue
#             # `file_of` the DECLARATION, not the expression: a merged multi-file
#             # program has no source_file of its own, and each declaration knows
#             # its own (ces.file_of's docstring — the fix for `at :4:5`).
#             ces._ces.report_error(
#                 9039, ces.file_of(owner_decl) or ces.file_of(n),
#                 getattr(n, "line", 0) or 0, getattr(n, "col", 0) or 0,
#                 stop_compilation=False, at=n,
#                 detail=(f"the CONVERSIONS host `{host}` provides the `{target}` "
#                         f"operator this uses, but is emitted AFTER the caller — "
#                         f"its `_cv_*` functions are not declared yet. Bind the "
#                         f"primitive directly (FOREIGN BIND) instead of routing "
#                         f"through a host, or break the dependency that forces "
#                         f"this order."))
#             return
#
#
#     # ── boundary-POD struct emit (Step B: Emitter-free) ──────────────────────────
