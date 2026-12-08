# ────────────────────────────────────────────────────────────────────────────
# compiler/analyze/union_diagnostics.py — UNION kernel-only gate (E6062)
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
"""`UNION` is a kernel-internal storage construct (Stage 0 of the number/complex
substrate). It holds exactly one of its typed arms at a time, carries NO
discriminant of its own — the enclosing value-class owns the tag — and lowers to
a C++ `union`. That is unsafe machinery, sound only when encapsulated behind a
kernel value-class. A `UNION` declared outside the ENVZN kernel is therefore a
fatal error (E6062), mirroring the `_cxx*`-reserved-outside-kernel gate (E6059).

This pass only checks *declaration* placement: a `UNION` type cannot be named by
a non-kernel module (it would not resolve), so gating the declaration suffices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import primitives

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def validate_union_kernel_only(program: "Program", module_name: str, src: str = "") -> None:
    """Fatal E6062 on any `UNION` declared outside the ENVZN kernel."""
    if module_name == "ENVZN":
        return
    for u in getattr(program, "unions", ()) or ():
        if ces._ces:
            ces._ces.report_fatal(6062, src, 0, 0, at=u)
        raise ValueError(
            f"E6062: Module {module_name!r} declares UNION {u.name!r}. "
            f"UNION is a kernel-internal storage construct (it lowers to a C++ "
            f"union and is sound only behind a kernel value-class that owns the "
            f"tag). Declare it only in the ENVZN kernel."
        )


# ── E6110 — what a UNION arm may be (opaque-union-storage-design §6 item 4) ──
# A union holds one arm at a time and moves by its bytes, so every arm must be
# something whose bytes ARE the value, or a handle the enclosing value class
# drops by its tag:
#   value  — a scalar primitive, an enum, `UNSAFE.HANDLE`, a value-class-backed
#            primitive (`number`, `complex`, `decimal128`), or a STRUCT / UNION /
#            VALUE CLASS whose own fields are values;
#   owning — a plain class or interface handle (`Cloneable obj`);
#   ref    — a REFERENCE arm, a raw pointer that owns nothing — legal only in a
#            union with no owning arm (a borrow beside an owner would make the
#            union neither copyable nor droppable by one rule).
# Refused: an array (it owns a heap buffer: hold it behind a class handle), a
# SHARED or WEAK arm (a count the union cannot keep), a SHARED CLASS, and a
# struct or value class with a heap field.
def _tables(program):
    return getattr(program, "symbols", None)


def _lookup(program, kind: str, name: str):
    own = {x.name: x for x in (getattr(program, kind, None) or [])}
    if name in own:
        return own[name]
    t = _tables(program)
    table = getattr(t, kind, None) if t is not None else None
    return table.get(name) if isinstance(table, dict) else None


def _is_interface(program, name: str) -> bool:
    return _lookup(program, "interfaces", name) is not None


def _arm_kind(field_decl, program, visiting: frozenset = frozenset()):
    """`("value" | "owning" | "ref", None)` for a legal arm, `(None, reason)` else."""
    from compiler.common import primitives
    from compiler.common.ast_nodes import ClassKind

    t = field_decl.type
    if (
        getattr(field_decl, "is_reference", False)
        or getattr(field_decl, "is_mutable_reference", False)
        or getattr(t, "is_reference", False)
        or getattr(t, "is_mutable_reference", False)
    ):
        return "ref", None
    if (
        getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
        or getattr(t, "is_sso", False)
    ):
        return None, "an array arm owns a heap buffer; hold it behind a class handle"
    mods = {str(m).upper() for m in (getattr(field_decl, "modifiers", None) or [])}
    if mods & {"SHARED", "WEAK"}:
        return None, "a SHARED or WEAK arm carries a count the union cannot keep"
    name = getattr(t, "name", "") or ""
    adjs = {str(a).upper() for a in (getattr(t, "runtime_adjectives", None) or [])}
    if "UNSAFE" in adjs and name == "HANDLE":
        return "value", None
    if primitives.is_primitive(name):
        return "value", None
    if _lookup(program, "enums", name) is not None:
        return "value", None
    if _is_interface(program, name):
        return "owning", None
    decl = _lookup(program, "structs", name) or _lookup(program, "unions", name)
    if decl is not None:
        return _value_fields(decl, program, visiting)
    c = _lookup(program, "classes", name)
    if c is None:
        return None, f"`{name}` is not a type a union arm can hold"
    if getattr(c, "is_primitive", False) or getattr(c, "class_kind", None) is ClassKind.VALUE_CLASS:
        return _value_fields(c, program, visiting)
    if getattr(c, "is_shared", False):
        return None, "a SHARED CLASS handle carries a count the union cannot keep"
    return "owning", None


def _value_fields(decl, program, visiting: frozenset):
    """A by-value arm is legal when every field of it is itself a value: an owning
    handle or a borrow INSIDE a value is a field the union cannot drop or copy."""
    if decl.name in visiting:
        return "value", None
    for f in getattr(decl, "fields", None) or []:
        if getattr(f, "is_constant", False):
            continue
        kind, why = _arm_kind(f, program, visiting | {decl.name})
        if kind != "value":
            return None, (
                f"`{decl.name}` field `{f.name}` "
                + (why if why else "is not a plain value: it owns or borrows")
            )
    return "value", None


def _report(code: int, node, src: str, detail: str) -> None:
    if ces._ces:
        ces._ces.report_error(
            code,
            getattr(node, "source_file", "") or src,
            getattr(node, "line", 0) or 0,
            getattr(node, "col", 0) or 0,
            at=node,
            stop_compilation=False,
            detail=detail,
        )
    else:
        raise ValueError(f"E{code}: {detail}")


def validate_union_arms(program: "Program", module_name: str, src: str = "") -> None:
    """E6110 on a UNION arm outside the allowed set."""
    for u in getattr(program, "unions", ()) or ():
        kinds = []
        for f in u.fields:
            kind, why = _arm_kind(f, program)
            if kind is None:
                _report(6110, f, src, f"UNION {u.name} arm `{f.name}`: {why}")
            kinds.append((f, kind))
        owning = any(k == "owning" for _f, k in kinds)
        if owning:
            for f, k in kinds:
                if k == "ref":
                    _report(
                        6110,
                        f,
                        src,
                        f"UNION {u.name} arm `{f.name}`: a REFERENCE arm cannot sit beside "
                        f"an owning arm — the union would be neither copyable nor "
                        f"droppable by one rule",
                    )
        # The positive branch (Phase 9 of 11, step 4): a kernel UNION (E6062) whose
        # every arm is one a union can hold, and no borrow beside an owner (E6110).
        if (
            module_name == "ENVZN"
            and all(k is not None for _f, k in kinds)
            and not (owning and any(k == "ref" for _f, k in kinds))
        ):
            ledger = getattr(program, "verdict_ledger", None)
            if (
                ledger is not None
                and ledger.has_entry(u)
                and ledger.entry_of(u).owes("UNION_ARMS_HOLDABLE")
            ):
                from compiler.analyze.acceptance.obligations import UNION_ARMS_HOLDABLE
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, u, UNION_ARMS_HOLDABLE, "union_arms")


# ── E6111 — when an owning arm may be written (§6 item 5, §4's invariant) ────
# The union never switches arms under a live owner. A write to an OWNING arm
# (`<root>.<union field>.<arm> := v`) constructs the handle in place over whatever
# bytes are there, so it is legal only where those bytes are known not to be a
# live arm:
#   (i)  a FRESH value — SELF inside an INIT, or a local this body declared as
#        `T p := CREATE T(...)` — the first write to it on any path, outside a loop;
#   (ii) a REFILL — the same arm of the same root was moved out earlier on this
#        path and not written since (`Cloneable held := .store.obj` … `.store.obj
#        := held`), which is how a failed narrowing puts the object back.
# `<root>.<union>.<arm> = EMPTY` is a RELEASE of the live arm, not a write, and is
# always legal: it is how CLEANUP drops the payload (its tag says which arm).
def _owning_arms(program) -> dict:
    """UNION name -> the names of its owning arms."""
    out: dict = {}
    for u in getattr(program, "unions", ()) or ():
        out[u.name] = {f.name for f in u.fields if _arm_kind(f, program)[0] == "owning"}
    return out


def _arm_path(expr):
    """`(root, union field, arm)` for `<root>.<field>.<arm>`, root "SELF" for `.f.a`."""
    from compiler.common.ast_nodes import FieldAccess, SelfRef, VarRef

    if not (isinstance(expr, FieldAccess) and isinstance(expr.obj, FieldAccess)):
        return None
    base = expr.obj.obj
    if isinstance(base, SelfRef):
        return ("SELF", expr.obj.field, expr.field)
    if isinstance(base, VarRef):
        return (base.name, expr.obj.field, expr.field)
    return None


_LOOPS = (
    "WhileStmt",
    "ForStmt",
    "ForInStmt",
    "ForEachStmt",
    "LoopIterStmt",
    "CStyleForStmt",
    "UntilStmt",
    "DoWhileStmt",
    "RepeatStmt",
    "ParallelStmt",
    "ConcurrentStmt",
)


def _branches(st) -> list | None:
    """The alternative bodies of a branching statement, or None."""
    n = type(st).__name__
    if n == "IfStmt":
        out = [getattr(st.if_clause, "body", None) or []]
        out += [getattr(c, "body", None) or [] for c in (st.elif_clauses or [])]
        out.append(st.else_body or [])
        return out
    if n in ("MatchStmt", "ValueMatchStmt"):
        clauses = st.when_clauses or []
        out = [getattr(c, "body", None) or [] for c in clauses]
        for extra in ("none_body", "default_body"):
            if getattr(st, extra, None):
                out.append(getattr(st, extra))
        return out
    if n == "WhenImplementsStmt":
        return [st.if_body or [], st.else_body or []]
    return None


def _nested_bodies(st) -> list:
    import dataclasses as _dc

    out: list = []
    if not _dc.is_dataclass(st):
        return out
    for f in _dc.fields(st):
        v = getattr(st, f.name, None)
        if (
            isinstance(v, list)
            and v
            and _dc.is_dataclass(v[0])
            and type(v[0]).__name__.endswith(("Stmt", "Decl"))
        ):
            out.append(v)
    return out


def validate_union_arm_writes(program: "Program", module_name: str, src: str = "") -> None:
    """E6111 on a write to an owning union arm that may overwrite a live arm."""
    from compiler.common.ast_nodes import AssignStmt, CreateExpr, NoneLit, SelfAssignStmt, VarDecl

    owning_by_union = {k: v for k, v in _owning_arms(program).items() if v}
    if not owning_by_union:
        return
    for c in getattr(program, "classes", None) or []:
        ufields = {
            f.name: f.type.name
            for f in c.fields
            if getattr(f.type, "name", None) in owning_by_union
        }
        if not ufields:
            continue
        owning = {(uf, a) for uf, un in ufields.items() for a in owning_by_union[un]}
        bodies = [(ini, True) for ini in ([c.init] if c.init else []) + list(c.extra_inits or [])]
        bodies += [(m, False) for m in (c.methods or [])]

        def target_of(st, owning=owning):
            if isinstance(st, SelfAssignStmt) and st.op in ("=", ":="):
                ch = list(st.chain or [])
                if len(ch) == 1 and (st.field, ch[0]) in owning:
                    return ("SELF", st.field, ch[0])
            if isinstance(st, AssignStmt) and st.op in ("=", ":="):
                ch = list(st.chain or [])
                if len(ch) == 2 and (ch[0], ch[1]) in owning:
                    return (st.name, ch[0], ch[1])
            return None

        def moved_out(st, owning=owning):
            init = None
            if isinstance(st, VarDecl) and st.op == ":=":
                init = st.init
            elif isinstance(st, AssignStmt) and st.op == ":=" and not (st.chain or []):
                init = st.expr
            p = _arm_path(init) if init is not None else None
            return p if (p is not None and p[1:] in owning) else None

        for decl, is_init in bodies:
            fresh: set = {"SELF"} if is_init else set()

            # `c` and `fresh` bound here: the walk is called within this iteration,
            # and the defaults say so (ruff B023).
            def walk(stmts, written: set, vacated: set, in_loop: bool, c=c, fresh=fresh):
                for st in stmts or []:
                    # A fresh value of this holder: `CREATE <holder>()`, or — for a
                    # PRIMITIVE's backing — `CREATE <the primitive>()` (`opaque`
                    # for `Opaque`), the spelling the kernel body writes.
                    if (
                        isinstance(st, VarDecl)
                        and isinstance(st.init, CreateExpr)
                        and (
                            st.init.class_name == c.name
                            or primitives.backing_class(st.init.class_name) == c.name
                        )
                    ):
                        fresh.add(st.name)
                        written.discard(st.name)
                    tgt = target_of(st)
                    if tgt is not None and not isinstance(st.expr, NoneLit):
                        root = tgt[0]
                        ok = tgt in vacated or (
                            root in fresh and root not in written and not in_loop
                        )
                        if not ok:
                            where = "SELF" if root == "SELF" else root
                            _report(
                                6111,
                                st,
                                src,
                                f"`{where}.{tgt[1]}.{tgt[2]}` may hold a live arm here — "
                                f"write an owning arm only into a value this body just "
                                f"built, or refill it after moving it out",
                            )
                        vacated.discard(tgt)
                        written.add(root)
                        continue
                    mv = moved_out(st)
                    if mv is not None:
                        vacated.add(mv)
                    br = _branches(st)
                    if br is not None:
                        outs = []
                        for b in br:
                            w, v = set(written), set(vacated)
                            walk(b, w, v, in_loop)
                            outs.append((w, v))
                        written |= set().union(*(w for w, _v in outs))
                        vac = [v for _w, v in outs]
                        vacated.intersection_update(*vac) if vac else None
                        continue
                    loop = type(st).__name__ in _LOOPS
                    for b in _nested_bodies(st):
                        walk(b, written, vacated, in_loop or loop)

            walk(list(getattr(decl, "body", None) or []), set(), set(), False)
