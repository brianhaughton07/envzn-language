# compiler/analyze/identity_diagnostics.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""identity_diagnostics — enforce that `Identity` is compiler-only-constructible.

`Identity` (the kernel reflection STRUCT, docs/specifications-drafted/
identity-reflection-design.md) is produced *only* by the `IDENTITY(subject)`
keyword intrinsic. A developer may name the type (a variable, a return type,
`Identity[]`) but may NOT construct one directly — a direct `CREATE Identity(...)`
is E2140. Mirrors the Task/Future not-user-constructible rule (E4103/E4104).

The compiler-synthesized construction is an `IrCreate` built in build_ir, never an
AST `CreateExpr`, so this AST pass never sees it — no false positive on the
intrinsic, and the kernel (which declares but never constructs Identity) is clean.
"""

from __future__ import annotations

# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk(s) below: dataclasses

from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk(s) below: CreateExpr

_IDENTITY = "Identity"


def _fire(code: int, src: str, line: int, at=None) -> None:
    """Route through CES when live (real compile → raises), and always raise so
    the pass-unit harness (ces._ces = None) can capture the code. Mirrors the
    concurrent_scope_diagnostics `_fire` idiom."""
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: E{code}")


def record_class_identities(program) -> None:
    """Every object class's own Identity facts, as `IDENTITY(<Class>)` reports them
    (identity_facts.CLASS_IDENTITY): what its EvType descriptor points at, so a
    runtime `IDENTITY(x)` through a lens returns the object's class (Q20). A
    template's uninstantiated declaration has none; its instances do."""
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
    default_src = getattr(program, "source_file", "") or ""
    # (a) forbid direct construction — E2140 (AST walk; report_fatal is a hard stop).
    # Every CREATE in the program, off the shared node index (Phase 7 step 8 of
    # the family sweep — step 9); the module-local reflective `_walk` it replaces
    # reached the same set, through the classes only.
    for entry in index_for(program, index, default_src).nodes_of_kind("CreateExpr"):
        node = entry.node
        cn = getattr(node, "class_name", "") or ""
        if cn == _IDENTITY:
            _fire(2140, entry.source_file or default_src, getattr(node, "line", 0) or 0, at=node)
    # (b) invalid subject — E2141. `expr_typing` (which alone has lexical scope)
    # recorded any bare subject that named neither a value nor a known type/
    # type-param; drain and fire here (this pass runs after expr typing).
    tables = getattr(program, "symbols", None)
    # The positive branch (Phase 9 of 11, step 4): a subject the typer accepted.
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


# ── DEAD-CANDIDATE 2026-10-07 — the reflective walk E2140 used before the node index
# (Phase 7 step 9); remove after a clean full-suite run.
# for c in (getattr(program, "classes", None) or []):
#     _walk(c, getattr(c, "source_file", "") or default_src)
#
# def _walk(node, src: str) -> None:
#     """Recursive descent over the AST looking for `CREATE Identity(...)`. Recurses
#     only into lists/tuples and dataclass nodes — strings/ints/dicts terminate."""
#     if isinstance(node, CreateExpr):
#         cn = getattr(node, "class_name", "") or ""
#         bare = cn.rpartition("::")[2] if "::" in cn else cn
#         if bare == _IDENTITY:
#             _fire(2140, src, getattr(node, "line", 0) or 0, at=node)
#         for a in (node.args or []):
#             _walk(a, src)
#         return
#     if isinstance(node, (list, tuple)):
#         for x in node:
#             _walk(x, src)
#         return
#     if dataclasses.is_dataclass(node) and not isinstance(node, type):
#         src = getattr(node, "source_file", "") or src
#         for f in dataclasses.fields(node):
#             _walk(getattr(node, f.name, None), src)
