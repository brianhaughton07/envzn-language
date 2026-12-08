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
    """Does:    rejects any `UNION` declared outside the ENVZN kernel.
    When:    the analyzer pipeline, through the pass pipeline_definition registers;
             tests/test_union.py.
    Expects: program: the analyzed Program. module_name: the module being compiled. src: the source
             path.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for the ENVZN kernel or a module that declares no UNION.
    Errors:  E6062 at the first UNION; it is fatal, so the build fails. With no CES engine, a
             ValueError naming the module and the union.
    """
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


# ── E6110 — what a UNION arm may be ──────────────────────────────────────────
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
    """Does:    reads the program's symbol tables.
    When:    _lookup.
    Expects: program: the analyzed Program.
    Returns: `program.symbols`, or None when it has none.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    return getattr(program, "symbols", None)


def _lookup(program, kind: str, name: str):
    """Does:    finds a declaration by kind and name: this program's own first, then the symbol
             tables'.
    When:    _arm_kind and _is_interface.
    Expects: program: the analyzed Program. kind: a Program list and symbol-table attribute name
             (`interfaces`, `enums`, `structs`, `unions`, `classes`). name: the bare name.
    Returns: the declaration; None when neither has it or the table is not a dict.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    own = {x.name: x for x in (getattr(program, kind, None) or [])}
    if name in own:
        return own[name]
    t = _tables(program)
    table = getattr(t, kind, None) if t is not None else None
    return table.get(name) if isinstance(table, dict) else None


def _is_interface(program, name: str) -> bool:
    """Does:    tests whether a name is a known interface.
    When:    _arm_kind.
    Expects: program: the analyzed Program. name: a type name.
    Returns: True when _lookup finds it among the interfaces.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _lookup(program, "interfaces", name) is not None


def _arm_kind(field_decl, program, visiting: frozenset = frozenset()):
    """Does:    classifies a UNION arm, or a field inside a by-value arm, as one a union can hold.
    When:    validate_union_arms; _owning_arms; _value_fields, for each field of a by-value arm.
    Expects: field_decl: a field declaration. program: the analyzed Program. visiting: the by-value
             types already being expanded, which stops a recursive one.
    Returns: ("ref", None) for a REFERENCE or MUTABLE REFERENCE arm; ("value", None) for
             `UNSAFE.HANDLE`, a primitive, an enum, or a STRUCT / UNION / value class whose own
             fields are values; ("owning", None) for an interface or plain class handle; (None,
             reason) for an array, a SHARED or WEAK arm, a SHARED CLASS, an unknown type, or a
             by-value type with a non-value field.
    Mutates: nothing.
    Fails:   returns (None, reason) as above.
    Errors:  never.
    """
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
    """Does:    tests whether every non-CONSTANT field of a by-value arm's type is itself a value:
             an owning handle or a borrow INSIDE a value is a field the union cannot drop or
             copy.
    When:    _arm_kind, for a STRUCT, UNION, value class or value-class-backed primitive.
    Expects: decl: the type's declaration. program: the analyzed Program. visiting: the types
             already being expanded.
    Returns: ("value", None) when every field is a value, or when `decl` is already being visited;
             (None, reason) naming the first field that is not.
    Mutates: nothing.
    Fails:   returns (None, reason) as above.
    Errors:  never.
    """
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
    """Does:    reports one union diagnostic and lets the pass continue.
    When:    validate_union_arms (E6110); validate_union_arm_writes (E6111).
    Expects: code: the error number. node: the field or statement to span. src: the fallback file.
             detail: the per-site message.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E<code> through CES with stop_compilation=False: it reports and continues. With no CES
             engine, a ValueError carrying detail.
    """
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
    """Does:    checks every arm of every UNION is one a union can hold, and that no REFERENCE arm
             sits beside an owning arm; then vouches UNION_ARMS_HOLDABLE for a kernel UNION that
             passes.
    When:    the analyzer pipeline, through the pass pipeline_definition registers.
    Expects: program: the analyzed Program. module_name: the module being compiled. src: the source
             path.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   vouches nothing outside the ENVZN kernel, when no ledger is open, or when the union
             does not owe UNION_ARMS_HOLDABLE.
    Errors:  E6110 for each arm outside the allowed set and each REFERENCE arm beside an owner; it
             reports and continues. With no CES engine the first raises ValueError.
    """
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
        # The positive branch: a kernel UNION (E6062) whose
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


# ── E6111 — when an owning arm may be written ────────────────────────────────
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
    """Does:    maps each UNION to the names of its owning arms.
    When:    validate_union_arm_writes; access_proofs.
    Expects: program: the analyzed Program.
    Returns: {union name: set of owning arm names}; a union with none maps to an empty set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: dict = {}
    for u in getattr(program, "unions", ()) or ():
        out[u.name] = {f.name for f in u.fields if _arm_kind(f, program)[0] == "owning"}
    return out


def _arm_path(expr):
    """Does:    reads a two-level field path `<root>.<union field>.<arm>`.
    When:    validate_union_arm_writes's moved_out, on a `:=` initializer.
    Expects: expr: an expression, or None.
    Returns: (root, union field, arm), with root "SELF" for `.f.a` or the local's name for `x.f.a`;
             None for any other shape.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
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
    """Does:    lists the alternative bodies of a branching statement.
    When:    validate_union_arm_writes's walk, so each alternative is walked with its own copy of
             the state.
    Expects: st: a statement.
    Returns: for an IF, its IF, ELSE-IF and ELSE bodies; for a MATCH or value MATCH, its WHEN bodies
             plus a non-empty NONE or DEFAULT body; for a WHEN IMPLEMENTS, its two bodies; None for
             any other statement.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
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
    """Does:    lists the statement lists a non-branching statement carries, read off its dataclass
             fields.
    When:    validate_union_arm_writes's walk, for loops and other block statements.
    Expects: st: a statement.
    Returns: every non-empty list field whose first element is a `*Stmt` or `*Decl` dataclass; empty
             for a non-dataclass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    rejects a write to an owning union arm that may overwrite a live arm: legal only
             into a FRESH value (SELF in an INIT, or a local this body built with CREATE, first
             written on the path and outside a loop) or as a REFILL of the same arm moved out
             earlier on the path.
    When:    the analyzer pipeline, through the pass pipeline_definition registers.
    Expects: program: the analyzed Program. module_name: unused. src: the fallback source path.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no UNION has an owning arm. Only INIT, extra INIT and METHOD bodies
             of classes with a union field are walked. `<root>.<union>.<arm> = EMPTY` is a RELEASE,
             not a write, and is always legal.
    Errors:  E6111 for each such write; it reports and continues. With no CES engine the first
             raises ValueError.
    """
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
            """Does:    reads the owning arm a statement writes with `=` or `:=`.
            When:    walk, for each statement.
            Expects: st: a statement. owning: the class's (union field, arm) pairs that own.
            Returns: ("SELF", field, arm) for `.field.arm =`; (local, field, arm) for
                     `local.field.arm =`; None for anything else.
            Mutates: nothing.
            Fails:   returns None as above.
            Errors:  never.
            """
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
            """Does:    reads the owning arm a `:=` binding moves out (`Cloneable held :=
                     .store.obj`).
            When:    walk, for each statement that writes no arm.
            Expects: st: a statement. owning: the class's owning (union field, arm) pairs.
            Returns: (root, field, arm) when a `:=` VarDecl, or a chainless `:=` AssignStmt, takes
                     an owning arm; None otherwise.
            Mutates: nothing.
            Fails:   returns None as above.
            Errors:  never.
            """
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
                """Does:    walks a body in order, tracking fresh roots, written roots and vacated
                         arms, and judges each owning-arm write.
                When:    validate_union_arm_writes, once per INIT and METHOD body; recursively for
                         branches and nested bodies.
                Expects: stmts: a statement list. written: roots already written on this path.
                         vacated: arms moved out and not written since. in_loop: whether a loop
                         encloses these statements. c, fresh: bound per iteration (ruff B023).
                Returns: nothing.
                Mutates: written, vacated and fresh. After a branch, `written` gains every
                         alternative's and `vacated` keeps only what every alternative left vacated.
                Fails:   never.
                Errors:  E6111 through _report for each write that may overwrite a live arm.
                """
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


# ── E6119 — a UNION arm is read only where its tag names it ──────────────────
# Each arm of a union names, with `WHEN <Enum>.<CASE>`, the value of the
# enclosing value class's tag that says it is live; the tag is that class's
# field of the arms' enum type. A read of arm `a` of `x.<union field>` is legal
# only where the walk has proven `x.<tag>` holds `a`'s WHEN value. The walk keeps,
# per object path (`SELF`, `v`, `v.imag`), the set of tag values still possible,
# and narrows it by:
#   a MATCH on the tag, in each WHEN arm and in the DEFAULT;
#   `IF x.tag == E.CASE` / `!=`, inside the THEN, each ELSE IF, and the ELSE;
#   `AND` inside a THEN, `OR` in what follows a failed test, NOT;
#   elimination: after an IF whose THEN always ends in RETURN, PANIC,
#   UNREACHABLE!, BREAK or CONTINUE, the values that THEN took are gone;
#   an assignment of `E.CASE` to the tag, which is how an INIT proves its own reads.
# A method call proves nothing. Writes to arms are not judged here. Not followed:
# a tag read through a local copy, a path whose type is not declared in the body.
# Whether a UNION with no WHEN on any arm is itself E6119. True: every union must
# name each arm's tag value. False leaves such a union unjudged: its reads are not
# checked and it is no error.
REQUIRE_UNION_TAGS = True

_TERMINATORS = (
    "ReturnStmt",
    "MultiReturnStmt",
    "PanicStmt",
    "UnreachableStmt",
    "BreakStmt",
    "ContStmt",
)
_SEQUENTIAL = ("UnsafeStmt", "SynchronizedStmt")


def _union_tags(program, src: str) -> dict:
    """Does:    reads each UNION's `WHEN` values and reports a union whose arms do not each name
             one distinct case of one enum.
    When:    validate_union_arm_reads, first.
    Expects: program: the analyzed Program. src: the fallback source path.
    Returns: {union name: (enum name, enum cases in order, {arm name: case})} for each union
             whose arms are well tagged; a union with an error is left out.
    Mutates: nothing.
    Fails:   a union whose enum is not found is reported and left out. A union with no WHEN on
             any arm is left out, and reported only when REQUIRE_UNION_TAGS is True.
    Errors:  E6119 for a union with no WHEN on any arm (when REQUIRE_UNION_TAGS), an arm without
             WHEN beside one with it, arms naming two enums, a name that is no case of its enum,
             and two arms naming one case; it reports and continues.
    """
    out: dict = {}
    for u in getattr(program, "unions", ()) or ():
        arms = list(u.fields)
        tagged = [f for f in arms if getattr(f, "union_tag", None)]
        if not tagged:
            if REQUIRE_UNION_TAGS:
                _report(
                    6119,
                    u,
                    src,
                    f"UNION {u.name} names no tag value: every arm needs `WHEN <Enum>.<CASE>`",
                )
            continue
        bad = False
        for f in arms:
            if not getattr(f, "union_tag", None):
                _report(6119, f, src, f"UNION {u.name} arm `{f.name}` needs `WHEN <Enum>.<CASE>`")
                bad = True
        enums = sorted({f.union_tag.split(".", 1)[0] for f in tagged})
        if len(enums) > 1:
            _report(
                6119,
                u,
                src,
                f"UNION {u.name} arms name values of {', '.join(enums)}: name cases of one enum",
            )
            continue
        enum = _lookup(program, "enums", enums[0])
        if enum is None:
            _report(6119, u, src, f"UNION {u.name}: `{enums[0]}` is not an enum")
            continue
        cases = [str(getattr(c, "name", c)) for c in (getattr(enum, "cases", None) or [])]
        by_arm: dict = {}
        seen: dict = {}
        for f in tagged:
            case = f.union_tag.split(".", 1)[1]
            if case not in cases:
                _report(6119, f, src, f"UNION {u.name} arm `{f.name}`: {f.union_tag} is no case")
                bad = True
            elif case in seen:
                _report(
                    6119,
                    f,
                    src,
                    f"UNION {u.name} arms `{seen[case]}` and `{f.name}` both name {f.union_tag}",
                )
                bad = True
            else:
                seen[case] = f.name
                by_arm[f.name] = case
        if not bad:
            out[u.name] = (enum.name, tuple(cases), by_arm)
    return out


def _holders(program, tags: dict, src: str) -> dict:
    """Does:    finds each class field that holds a tagged UNION and the class's tag field for it.
    When:    validate_union_arm_reads, after _union_tags.
    Expects: program: the analyzed Program. tags: _union_tags's result. src: the fallback path.
    Returns: {class name: {union field: (tag field, enum cases, {arm: case})}}.
    Mutates: nothing.
    Fails:   a union field with no single tag field is reported and left out.
    Errors:  E6119 for a union field whose class has no field of the arms' enum type, or more
             than one; it reports and continues.
    """
    out: dict = {}
    for c in getattr(program, "classes", None) or []:
        for f in c.fields or []:
            un = getattr(f.type, "name", None)
            if un not in tags:
                continue
            enum_name, cases, by_arm = tags[un]
            tag_fields = [g.name for g in c.fields if getattr(g.type, "name", None) == enum_name]
            if len(tag_fields) != 1:
                _report(
                    6119,
                    f,
                    src,
                    f"`{c.name}.{f.name}` holds UNION {un}, so {c.name} needs exactly one "
                    f"{enum_name} field as its tag",
                )
                continue
            out.setdefault(c.name, {})[f.name] = (tag_fields[0], cases, by_arm)
    return out


def validate_union_arm_reads(program: "Program", module_name: str, src: str = "") -> None:
    """Does:    checks each UNION's arms name their tag values, then rejects a read of a union arm
             where the walk has not proven the tag names that arm.
    When:    the analyzer pipeline, through the pass pipeline_definition registers, after
             union_arm_writes.
    Expects: program: the analyzed Program. module_name: unused. src: the fallback source path.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch, for each proven read.
    Fails:   does nothing when the program declares no UNION. Walks every INIT, METHOD, CLEANUP
             and operator body of every class, and every CONVERSIONS operator and helper. A read
             through a path whose type the body does not declare is not judged.
    Errors:  E6119 for each declaration fault _union_tags and _holders find, and for each arm read
             whose tag may name another arm; it reports and continues. With no CES engine the
             first raises ValueError.
    """
    from compiler.common.ast_nodes import (
        AssignStmt,
        BinaryExpr,
        FieldAccess,
        IfStmt,
        SelfAssignStmt,
        SelfRef,
        UnaryExpr,
        ValueMatchStmt,
        VarDecl,
        VarRef,
    )
    import dataclasses as _dc

    if not (getattr(program, "unions", None) or []):
        return
    holders = _holders(program, _union_tags(program, src), src)
    if not holders:
        return
    classes = {c.name: c for c in (getattr(program, "classes", None) or [])}
    reported: set = set()

    def cls_of(tname):
        """Does:    names the class a type spelling stands for: a primitive's backing class, or
                 the name itself.
        When:    type_of.
        Expects: tname: a type name, or None.
        Returns: the class name; None for None.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        if not tname:
            return None
        return primitives.backing_class(tname) or tname

    def type_of(parts, owner, env):
        """Does:    resolves the class of a field path rooted at SELF or a declared name.
        When:    path_of, tag_target.
        Expects: parts: the path's names, the first "SELF" or a local. owner: the class whose body
                 is walked, or None. env: {local or parameter: type name}.
        Returns: the class name at the end of the path; None when any step is unknown.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        cur = owner.name if parts[0] == "SELF" and owner is not None else cls_of(env.get(parts[0]))
        for p in parts[1:]:
            c = classes.get(cur) if cur else None
            if c is None:
                return None
            ft = next((getattr(f.type, "name", None) for f in c.fields if f.name == p), None)
            cur = cls_of(ft)
        return cur

    def path_of(expr, owner, env):
        """Does:    reads an expression as a field path: `.a.b`, `x.a.b`, SELF or a bare name.
        When:    tag_of, check_read.
        Expects: expr: an expression. owner, env: as type_of.
        Returns: (key, class name) with key "SELF", "x" or "x.a"; None for any other shape or an
                 unknown type.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        parts: list = []
        e = expr
        while isinstance(e, FieldAccess):
            parts.insert(0, e.field)
            e = e.obj
        if isinstance(e, SelfRef):
            parts.insert(0, "SELF")
        elif isinstance(e, VarRef):
            parts.insert(0, e.name)
        else:
            return None
        cname = type_of(parts, owner, env)
        return (".".join(parts), cname) if cname else None

    def tag_of(expr, owner, env):
        """Does:    reads `x.<tag>`, the tag field of a class that holds a tagged union.
        When:    facts.
        Expects: expr: an expression. owner, env: as type_of.
        Returns: (key of x, the enum's cases); None for anything else.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        if not isinstance(expr, FieldAccess):
            return None
        p = path_of(expr.obj, owner, env)
        if p is None:
            return None
        for tag_field, cases, _arms in holders.get(p[1], {}).values():
            if tag_field == expr.field:
                return (p[0], cases)
        return None

    def case_of(expr, cases):
        """Does:    reads an enum case written `E.CASE` or `CASE`.
        When:    facts, assign, the MATCH arms.
        Expects: expr: an expression. cases: the enum's cases.
        Returns: the case name; None when expr is not one of cases.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        if isinstance(expr, FieldAccess) and isinstance(expr.obj, VarRef):
            name = expr.field
        elif isinstance(expr, VarRef):
            name = expr.name
        else:
            return None
        return name if name in cases else None

    def facts(cond, truth, owner, env):
        """Does:    lists what a condition proves about tags when it evaluates to truth.
        When:    narrow.
        Expects: cond: a condition. truth: the value it took. owner, env: as type_of.
        Returns: [(key, cases, keep)]: key's tag lies in the set keep.
        Mutates: nothing.
        Fails:   returns [] for a condition that proves nothing, such as a method call.
        Errors:  never.
        """
        if isinstance(cond, UnaryExpr) and cond.op in ("!", "NOT"):
            return facts(cond.expr, not truth, owner, env)
        if not isinstance(cond, BinaryExpr):
            return []
        if cond.op in ("&&", "AND"):
            if not truth:
                return []
            return facts(cond.left, True, owner, env) + facts(cond.right, True, owner, env)
        if cond.op in ("||", "OR"):
            if truth:
                return []
            return facts(cond.left, False, owner, env) + facts(cond.right, False, owner, env)
        if cond.op not in ("==", "!="):
            return []
        for side, other in ((cond.left, cond.right), (cond.right, cond.left)):
            t = tag_of(side, owner, env)
            if t is None:
                continue
            case = case_of(other, t[1])
            if case is None:
                return []
            if (cond.op == "==") == truth:
                return [(t[0], t[1], frozenset({case}))]
            return [(t[0], t[1], frozenset(t[1]) - {case})]
        return []

    def narrow(state, cond, truth, owner, env):
        """Does:    applies what a condition proves to a copy of the state.
        When:    the expression scan and the walk, at each test.
        Expects: state: {key: possible tag values}. cond, truth, owner, env: as facts.
        Returns: the narrowed copy; None when some tag has no value left, so the path is dead.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        out = dict(state)
        for key, cases, keep in facts(cond, truth, owner, env):
            out[key] = out.get(key, frozenset(cases)) & keep
            if not out[key]:
                return None
        return out

    def check_read(fa, state, owner, env):
        """Does:    judges one `x.<union field>.<arm>` read against the state.
        When:    scan, at each FieldAccess.
        Expects: fa: a FieldAccess. state, owner, env: as narrow.
        Returns: nothing.
        Mutates: reported: gains fa's nid when it reports. The verdict ledger: a proven read
                 vouches UNION_ARM_READ_PROVEN where it is owed.
        Fails:   does nothing for a FieldAccess that names no tagged arm.
        Errors:  E6119 through _report when the tag may name another arm.
        """
        if not isinstance(fa.obj, FieldAccess):
            return
        p = path_of(fa.obj.obj, owner, env)
        if p is None:
            return
        held = holders.get(p[1], {}).get(fa.obj.field)
        if held is None or fa.field not in held[2]:
            return
        tag_field, cases, arms = held
        need = arms[fa.field]
        have = state.get(p[0], frozenset(cases))
        if have <= {need}:
            ledger = getattr(program, "verdict_ledger", None)
            if (
                ledger is not None
                and ledger.has_entry(fa)
                and ledger.entry_of(fa).owes("UNION_ARM_READ_PROVEN")
            ):
                from compiler.analyze.acceptance.obligations import UNION_ARM_READ_PROVEN
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, fa, UNION_ARM_READ_PROVEN, "union_arm_reads")
            return
        if fa.nid in reported:
            return
        reported.add(fa.nid)
        where = "" if p[0] == "SELF" else p[0]
        others = [c for c in cases if c in have and c != need]
        if len(others) <= 3:
            said = f"may be {' or '.join(others)} here"
        else:
            said = f"is not known to be {need} here"
        _report(6119, fa, src, f"`{where}.{tag_field}` {said}; arm `{fa.field}` needs {need}")

    def scan(e, state, owner, env):
        """Does:    judges every arm read inside an expression, narrowing across AND and OR.
        When:    the walk, on each statement's expressions.
        Expects: e: an expression, a list of them, or anything else. state, owner, env: as
                 narrow.
        Returns: nothing.
        Mutates: reported, through check_read.
        Fails:   never.
        Errors:  E6119 through check_read.
        """
        if isinstance(e, list | tuple):
            for x in e:
                scan(x, state, owner, env)
            return
        if not _dc.is_dataclass(e) or isinstance(e, type):
            return
        if isinstance(e, BinaryExpr) and e.op in ("&&", "AND", "||", "OR"):
            scan(e.left, state, owner, env)
            right = narrow(state, e.left, e.op in ("&&", "AND"), owner, env)
            if right is not None:
                scan(e.right, right, owner, env)
            return
        if isinstance(e, FieldAccess):
            check_read(e, state, owner, env)
        for f in _dc.fields(e):
            scan(getattr(e, f.name, None), state, owner, env)

    def assigned_roots(st) -> set:
        """Does:    collects the roots a statement, and every statement nested in it, assigns.
        When:    the walk, before a loop or another block it does not follow in order.
        Expects: st: a statement, a list, or anything else.
        Returns: the set of roots: "SELF" for `.f = …`, the name for `x… = …` and a declaration.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out: set = set()
        if isinstance(st, list | tuple):
            for x in st:
                out |= assigned_roots(x)
            return out
        if not _dc.is_dataclass(st) or isinstance(st, type):
            return out
        if isinstance(st, SelfAssignStmt):
            out.add("SELF")
        elif isinstance(st, AssignStmt | VarDecl):
            out.add(st.name)
        for f in _dc.fields(st):
            out |= assigned_roots(getattr(st, f.name, None))
        return out

    def forget(state, roots):
        """Does:    drops every path rooted at one of roots from the state.
        When:    the walk, at an assignment and before a loop.
        Expects: state: as narrow. roots: root names.
        Returns: nothing.
        Mutates: state.
        Fails:   never.
        Errors:  never.
        """
        for k in [k for k in state if k.split(".", 1)[0] in roots]:
            del state[k]

    def assign(state, parts, expr, owner, env):
        """Does:    records an assignment to the path parts: a tag set to `E.CASE` names that case,
                 any other write to a path forgets it and everything under it.
        When:    the walk, at `=`, `:=` and `=@`.
        Expects: state: as narrow. parts: the target's names, the first "SELF" or a local.
                 expr: the value assigned. owner, env: as type_of.
        Returns: nothing.
        Mutates: state.
        Fails:   never.
        Errors:  never.
        """
        full = ".".join(parts)
        for k in [k for k in state if k == full or k.startswith(full + ".")]:
            del state[k]
        if len(parts) < 2:
            return
        prefix = ".".join(parts[:-1])
        cname = type_of(parts[:-1], owner, env)
        for tag_field, cases, _arms in holders.get(cname, {}).values() if cname else ():
            if tag_field == parts[-1]:
                case = case_of(expr, cases)
                if case is not None:
                    state[prefix] = frozenset({case})
                else:
                    state.pop(prefix, None)

    def join(outs):
        """Does:    merges the states that reach the end of a set of alternatives.
        When:    the walk, after an IF or a MATCH.
        Expects: outs: each alternative's end state, None for one that never falls through.
        Returns: the merged state, keeping a key only where every live alternative has it; None
                 when no alternative falls through.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        live = [o for o in outs if o is not None]
        if not live:
            return None
        out = {}
        for k in live[0]:
            if all(k in o for o in live):
                out[k] = frozenset().union(*(o[k] for o in live))
        return out

    def walk(stmts, state, owner, env):
        """Does:    walks a body in order, judging arm reads and following the tags' values.
        When:    validate_union_arm_reads, once per body; recursively for nested bodies.
        Expects: stmts: a statement list. state: {key: possible tag values} on entry. owner, env:
                 as type_of; env gains each declaration.
        Returns: the state at the end of the body; None when every path through it ends in
                 RETURN, PANIC, UNREACHABLE!, BREAK or CONTINUE.
        Mutates: env; state is copied before it changes.
        Fails:   never.
        Errors:  E6119 through check_read.
        """
        state = dict(state)
        for st in stmts or []:
            n = type(st).__name__
            if isinstance(st, IfStmt):
                clauses = [st.if_clause] + list(st.elif_clauses or [])
                outs = []
                rest: dict | None = state
                for cl in clauses:
                    if rest is None:
                        break
                    scan(cl.cond, rest, owner, env)
                    inside = narrow(rest, cl.cond, True, owner, env)
                    outs.append(walk(cl.body, inside, owner, env) if inside is not None else None)
                    rest = narrow(rest, cl.cond, False, owner, env)
                if rest is not None:
                    outs.append(walk(st.else_body or [], rest, owner, env))
                nxt = join(outs)
                if nxt is None:
                    return None
                state = nxt
                continue
            if isinstance(st, ValueMatchStmt) and st.expr is not None:
                scan(st.expr, state, owner, env)
                t = tag_of(st.expr, owner, env)
                outs = []
                base = state.get(t[0], frozenset(t[1])) if t else frozenset()
                left: frozenset | None = base if t else None
                for cl in st.when_clauses or []:
                    scan(cl.pattern, state, owner, env)
                    case = case_of(cl.pattern, t[1]) if t and not cl.is_condition else None
                    arm_state = dict(state)
                    if t is not None and case is not None:
                        cur = (left if left is not None else base) & {case}
                        if left is not None:
                            left = left - {case}
                        if not cur:
                            outs.append(None)
                            continue
                        arm_state[t[0]] = cur
                    elif t is not None:
                        left = None
                    outs.append(walk(cl.body, arm_state, owner, env))
                if t is not None and left is not None and not left:
                    outs.append(None)
                else:
                    rest = dict(state)
                    if t is not None and left is not None:
                        rest[t[0]] = left
                    outs.append(walk(st.default_body or [], rest, owner, env))
                nxt = join(outs)
                if nxt is None:
                    return None
                state = nxt
                continue
            br = _branches(st)
            if br is not None:
                scan(getattr(st, "expr", None), state, owner, env)
                outs = [walk(b, state, owner, env) for b in br] + [state]
                state = join(outs) or {}
                continue
            if n in _SEQUENTIAL:
                scan(getattr(st, "mutex_expr", None), state, owner, env)
                nxt = walk(st.body, state, owner, env)
                if nxt is None:
                    return None
                state = nxt
                continue
            bodies = _nested_bodies(st)
            if bodies:
                forget(state, assigned_roots(st))
                for f in _dc.fields(st):
                    v = getattr(st, f.name, None)
                    if not any(v is b for b in bodies):
                        scan(v, state, owner, env)
                for b in bodies:
                    walk(b, state, owner, env)
                continue
            scan(st, state, owner, env)
            if isinstance(st, VarDecl):
                env[st.name] = getattr(st.type, "name", None)
                forget(state, {st.name})
            elif isinstance(st, SelfAssignStmt):
                assign(state, ["SELF", st.field, *list(st.chain or [])], st.expr, owner, env)
            elif isinstance(st, AssignStmt):
                assign(state, [st.name, *list(st.chain or [])], st.expr, owner, env)
            if n in _TERMINATORS:
                return None
        return state

    def body_of(decl, owner, params):
        """Does:    walks one body with its parameters' types.
        When:    validate_union_arm_reads, per INIT, METHOD, CLEANUP, operator and helper.
        Expects: decl: the declaration, or a bare statement list (CLEANUP). owner: its class, or
                 None. params: its parameters.
        Returns: nothing.
        Mutates: reported, through the walk.
        Fails:   never.
        Errors:  E6119 through the walk.
        """
        env = {p.name: getattr(p.type, "name", None) for p in params if p is not None}
        stmts = decl if isinstance(decl, list) else getattr(decl, "body", None) or []
        walk(list(stmts), {}, owner, env)

    for c in getattr(program, "classes", None) or []:
        decls = ([c.init] if c.init else []) + list(c.extra_inits or []) + list(c.methods or [])
        decls += list(getattr(c, "operators", None) or [])
        for d in decls:
            params = list(getattr(d, "params", None) or [])
            params.append(getattr(d, "from_param", None))
            body_of(d, c, params)
        if c.cleanup:
            body_of(list(c.cleanup), c, [])
    for cv in getattr(program, "conversions", None) or []:
        if any(cv is c for c in (getattr(program, "classes", None) or [])):
            continue
        for op in list(cv.operators or []) + list(getattr(cv, "helpers", None) or []):
            params = list(getattr(op, "params", None) or [])
            params.append(getattr(op, "from_param", None))
            body_of(op, None, params)
