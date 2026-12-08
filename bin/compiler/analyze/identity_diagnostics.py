# compiler/analyze/identity_diagnostics.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""identity_diagnostics — enforce that `Identity` is compiler-only-constructible.

`Identity` (the kernel reflection STRUCT) is produced *only* by the `IDENTITY(subject)`
keyword intrinsic. A developer may name the type (a variable, a return type,
`Identity[]`) but may NOT construct one directly — a direct `CREATE Identity(...)`
is E2140. Mirrors the Task/Future not-user-constructible rule (E4103/E4104).

The compiler-synthesized construction is an `IrCreate` built in build_ir, never an
AST `CreateExpr`, so this AST pass never sees it — no false positive on the
intrinsic, and the kernel (which declares but never constructs Identity) is clean.
"""

from __future__ import annotations


from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for

_IDENTITY = "Identity"


def _fire(code: int, src: str, line: int, at=None) -> None:
    """Does:    reports a fatal diagnostic, then raises so a caller with no CES engine still sees
             the code.
    When:    run, on a direct `CREATE Identity(...)`; mirrors the concurrent_scope_diagnostics
             `_fire` idiom.
    Expects: code: the diagnostic number. src, line: its location. at: the node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, fatal, so the build fails. With no engine (the
             pass-unit harness sets ces._ces = None), a ValueError naming the line and the code.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: E{code}")


def record_class_identities(program) -> None:
    """Does:    records every object class's own Identity facts, as `IDENTITY(<Class>)` reports
             them: what its EvType descriptor points at, so a runtime `IDENTITY(x)` through a lens
             returns the object's class (Q20).
    When:    the analyzer pipeline's `class_identities` pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying its symbol tables.
    Returns: nothing.
    Mutates: identity_facts.CLASS_IDENTITY, the process-wide table: one entry per object class,
             keyed by identity_facts.class_key.
    Fails:   does nothing when the program has no symbol tables. Skips a template's uninstantiated
             declaration (its instances are recorded instead), a class with no home module, and a
             class whose kind is not an object-class kind.
    Errors:  none of its own; an error computing a class's facts propagates.
    """
    from compiler.common import identity_facts as _idf
    from compiler.common.ast_nodes import TypeRef
    from compiler.analyze.templates import uses as template_uses

    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    for c in getattr(program, "classes", None) or ():
        if getattr(c, "type_params", None):
            continue
        module = template_uses.home_module(c, tables.current_module)
        if not module:
            continue
        facts = _idf.compute_fields(
            TypeRef(c.name, namespace=module), TypeRef(c.name, namespace=module), "", tables
        )
        if facts.kind in _idf.OBJECT_CLASS_KINDS:
            _idf.record_class(_idf.class_key(module, c.name), facts)


def run(program, index=None) -> None:
    """Does:    rejects a direct `CREATE Identity(...)`, since only the `IDENTITY(subject)`
             intrinsic may build one, and reports every IDENTITY subject the expression typer could
             not resolve.
    When:    the analyzer pipeline's `identity_diagnostics` pass (pipeline_definition), after
             expression typing.
    Expects: program: the analyzed Program. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: records an IDENTITY_SUBJECT_LEGAL proof (acceptance.proof.vouch) for each IdentityExpr
             whose subject the typer accepted.
    Fails:   does nothing for E2141 when no CES engine is active.
    Errors:  E2140 at the first `CREATE Identity(...)`, fatal, so the build fails. E2141 for each
             subject in the symbol tables' `identity_bad_subjects` (a bare name that is neither a
             value nor a known type), fatal, so the build fails; each RecoverableError is caught so
             every bad subject is reported.
    """
    default_src = getattr(program, "source_file", "") or ""
    # (a) forbid direct construction — E2140 (AST walk; report_fatal is a hard stop).
    # Every CREATE in the program, off the shared node index; the module-local
    # reflective `_walk` it replaces reached the same set, through the classes only.
    for entry in index_for(program, index, default_src).nodes_of_kind("CreateExpr"):
        node = entry.node
        cn = getattr(node, "class_name", "") or ""
        if cn == _IDENTITY:
            _fire(2140, entry.source_file or default_src, getattr(node, "line", 0) or 0, at=node)
    # (b) invalid subject — E2141. `expr_typing` (which alone has lexical scope)
    # recorded any bare subject that named neither a value nor a known type/
    # type-param; drain and fire here (this pass runs after expr typing).
    tables = getattr(program, "symbols", None)
    # The positive branch: a subject the typer accepted.
    good = getattr(tables, "identity_good_subjects", None) if tables else None
    if good:
        from compiler.analyze.acceptance.obligations import IDENTITY_SUBJECT_LEGAL
        from compiler.analyze.acceptance.proof import vouch

        for entry in index_for(program, index, default_src).nodes_of_kind("IdentityExpr"):
            if entry.node.nid in good:
                vouch(program, entry.node, IDENTITY_SUBJECT_LEGAL, "identity_diagnostics")
    bad = getattr(tables, "identity_bad_subjects", None) if tables else None
    if bad and ces._ces:
        from compiler.common.ces import RecoverableError

        for _name, src, line in bad:
            try:
                ces._ces.report_fatal(2141, src or "", line or 0, 0)
            except RecoverableError:
                pass
