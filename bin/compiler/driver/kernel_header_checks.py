# compiler/driver/kernel_header_checks.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Checks the driver runs over the kernel's emitted headers once they are on disk. They
report diagnostics, so they cannot live in the emitter."""

from __future__ import annotations

from pathlib import Path
import re

from compiler.cxx_emit.kernel_headers import _convert_nodes_in


def _check_emitted_conversion_order(program, out_dir: Path, order) -> None:
    """Does:    reports a CONVERSIONS host emitted BEFORE a host whose `_cv_*` operator its
             emitted header calls (E9039).
    When:    driver/pipeline._lower_and_emit_kernel, after the kernel's headers are written,
             since it reads them.
    Expects: program: the kernel's own view (cxx_emit/instances.kernel_view), whose
             `conversions` are the CONVERSIONS hosts. out_dir: where the headers were
             written. order: the header stems (`EV_<name>`) in include order.
    Returns: nothing.
    Mutates: nothing; it only reads the emitted headers.
    Fails:   does nothing outside a CES session. A host missing from `order`, or whose
             header cannot be read, is skipped; a reference to itself or to a host emitted
             earlier is not an error.
    Errors:  E9039 for the first misordered pair, reported and the compile continues
             (stop_compilation=False); the caret is on the host's first conversion node,
             or at line 0 when its operators hold none. Only the first pair is reported.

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
    comment said the caller then "keeps its raw Convert call". `Convert` no longer
    exists. There is no fallback, so a dropped edge emits a
    host after its caller and clang fails with "use of undeclared identifier" in
    a file the developer never touched.
    """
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
