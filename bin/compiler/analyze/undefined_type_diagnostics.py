# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/undefined_type_diagnostics.py — undefined type references
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.undefined_type_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   E2103 — every type name in a declaration position (field / INIT+method
#   signature / local) must resolve to a known type. A name that resolves to
#   nothing in the symbol universe (most commonly a cross-module type whose
#   dependency was never built — e.g. `Logger::Field` when Logger is absent)
#   is reported here as the AUTHORITATIVE "type not found" diagnostic.
#
#   Without this pass an unresolved type used as a qualified-template type-arg
#   (`Array[Logger::Field]`) fell through `template_qualifier`'s satisfaction
#   check to a misleading E2114 ("type-arg violates qualifier") — the reader
#   was told the wrong thing. This pass runs BEFORE the E2114 use-site check
#   (which now skips unresolved args via `name_resolves`), so the user is told
#   the type/dependency was not found, per the CES error-message protocol.
#
#   `name_resolves` is the single shared resolvability predicate — both this
#   pass and `template_qualifier_diagnostics` route through it so the two
#   phases cannot drift on what counts as "a known type".
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.undefined_type_diagnostics — E2103 undefined-type check.

Codes raised:
  E2103  type name resolves to no in-scope type (declaration position)

Runs for every module regardless of `language_version` — an unresolved type
is a defect under 1.x and 2.0 alike.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import declared_type_slots, index_for, type_params_in_scope
from compiler.analyze.resolve_names import ensure_names_resolved
# DEAD-CANDIDATE 2026-10-06 — used only by the retired statement walk below.
# from compiler.common.ast_nodes import VarDecl, IfStmt, MatchStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Type-position names that are real but live outside `symbols` + the primitive
# table. `void`/`Void`/`VOID` are intentionally absent from the primitive
# registry (primitives.py header); `STATUS` is the status type (not a
# primitive); the UNSAFE handle primitives can surface as bare type names.
# The declaration-free builtin names now live in `primitives.BUILTIN_TYPE_NAMES`
# so the cross-module validator reads the SAME list (they had drifted: that side
# knew the text builtins only because the kernel happens to declare them).
_SPECIAL_TYPE_NAMES = primitives.BUILTIN_TYPE_NAMES


def name_resolves(name: str, namespace, symbols) -> bool:
    """True if a bare type name resolves to *something* known — a primitive,
    a baked GROUP / `_cxx*` / UNSAFE handle reserved name, one of the special
    type names above, or a declared class/interface/struct/enum/group/union
    (bare or `ns::Name` qualified).

    Does NOT consider template type parameters in scope — callers that walk
    inside a templated body handle those separately (the enclosing class's
    `type_params`). This is the single source of truth shared with
    `template_qualifier_diagnostics` so the two passes agree on "known type"."""
    if not name or name == "?":
        # `?` is the multi-assign placeholder TypeRef; never a real type ref.
        return True
    if primitives.is_builtin_type_name(name):
        return True
    if symbols is None:
        return False
    declared = symbols.all_declared_names()
    if name in declared:
        return True
    if (
        namespace
        and hasattr(symbols, "declaration")
        and any(
            symbols.declaration(kind_table, name, namespace) is not None
            for kind_table in ("classes", "interfaces", "structs", "enums", "groups")
        )
    ):
        return True  # that module's declaration (Phase 8 of 11, step 6b)
    # FOREIGN_TYPE BIND handles (`FOREIGN_TYPE BIND (struct addrinfo *)
    # AddrInfo { ... }`, V1 Part E) name a typed C-struct handle. They live in
    # `foreign_type_names`, not the declared-type tables — and not in
    # `foreign_types`, which holds only the handles that declare fields.
    if name in getattr(symbols, "foreign_type_names", ()):
        return True
    # PRIVATE nested types (ENUM/STRUCT declared inside a CLASS body) are NOT
    # hoisted into the flat tables — that absence is the privacy boundary
    # (symbols.py). Within the owning class they are legitimate type names, so
    # accept any bare nested-type name (over-approx, consistent with the
    # type-parameter universe handling).
    for nested in getattr(symbols, "class_nested_enums", {}).values():
        if name in nested:
            return True
    for nested in getattr(symbols, "class_nested_structs", {}).values():
        if name in nested:
            return True
    return False


# ── DEAD-CANDIDATE 2026-10-13 — the program-wide union of type-parameter names.
# It made a parameter declared by ONE template a legal type name in every other
# declaration of the module (gh #417: a non-generic class naming `Elem` compiled,
# and was emitted as a C++ method template). The walk now asks each slot for the
# names its own enclosing declarations bind (`type_params_in_scope`). Remove
# after a clean full-suite run.
# def _type_param_universe(program: "Program") -> set:
#     """Every template type-parameter name declared anywhere in the program
#     (class-, INIT-, method-, and interface-level). Unioned across the whole
#     program — a safe over-approximation that mirrors
#     `expr_diagnostics._known_name_universe`: a name used as a type parameter
#     somewhere is treated as resolvable everywhere, so we never misfire on a
#     legitimate type-variable reference (`Array[T]` inside Array's own body)."""
#     tparams: set = set()
#     for c in program.classes:
#         tparams.update(getattr(c, "type_params", []) or [])
#         for init in ([c.init] if c.init is not None else []) + list(
#                 getattr(c, "extra_inits", []) or []):
#             tparams.update(getattr(init, "type_params", []) or [])
#         for m in c.methods:
#             tparams.update(getattr(m, "type_params", []) or [])
#     for iface in (getattr(program, "interfaces", []) or []):
#         tparams.update(getattr(iface, "type_params", []) or [])
#     return tparams


def diagnose_undefined_types(program: "Program", src: str = "", index=None) -> None:
    """E2103 — walk every TypeRef in a declaration position; report each whose
    name resolves to no in-scope type. Declaration positions only (field /
    signature / local types) — the same sites `template_qualifier` visits, so
    its E2114 guard and this pass cover identical ground."""
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    base_src = getattr(program, "source_file", "") or src
    # Dedup: one report per (file, line, qualified-name) — the same unresolved
    # type can reach the walk from several declaration slots.
    seen: set = set()

    # Every declaration-position TypeRef, read off the shared node index
    # (Phase 7 step 4). The walk this replaces followed fields, INIT/method
    # signatures and a hand-picked list of statement fields, so a type spelled
    # in a CATCH/RECOVER arm, a MATCH `NONE`/`DEFAULT` body, a CONVERSIONS
    # operator, CLEANUP, an interface signature or a multi-assign slot was
    # never asked whether it exists. FOREIGN declarations and FOREIGN_TYPE
    # field lists are left out: their types are C-side, owned by the BIND
    # checks (a bodyless handle such as `FOREIGN_TYPE BIND (struct sockaddr *)
    # SockAddr` is named only there, and is no entry in the type tables).
    index = index_for(program, index, base_src)
    ensure_names_resolved(program, index)
    # The names the resolve-names prepare refused (Phase 8 of 11, step 7) — the
    # decision this check reports. Node ids, as the prepare recorded them.
    refused = frozenset(getattr(program, "declared_type_refusals", None) or ())
    for entry, t, line in declared_type_slots(index):
        # A type parameter is legal only inside the declaration whose `GIVEN`
        # binds it — the slot's own enclosing CLASS / INTERFACE / STRUCT / generic
        # METHOD, whatever the parameter is named (gh #403, #417).
        _check_typeref(
            t,
            line,
            entry.source_file or base_src,
            symbols,
            type_params_in_scope(entry),
            seen,
            refused=refused,
        )

    # SUPERTYPES (2026-10-19). An EXTENDS / IMPLEMENTS name is a type reference
    # like any other, bare or module-qualified, a template form (`LinkedList[T]`)
    # or a concrete instantiation (`LinkedList[String]`). It was never walked
    # here, so `EXTENDS ENVZN::NoSuchList[T]` built without a word, and a wrong
    # argument count (`LinkedList[int32, int32]`, or none at all) reached clang.
    for entry in index.nodes_of_kind(("ClassDecl", "InterfaceDecl")):
        decl = entry.node
        refs = (
            [getattr(decl, "extends_ref", None)]
            + list(getattr(decl, "implements_refs", None) or ())
            + list(getattr(decl, "extends_refs", None) or ())
        )
        tparams = frozenset(getattr(decl, "type_params", None) or ())
        d_src = entry.source_file or base_src
        for ref in refs:
            if ref is None or not getattr(ref, "name", None):
                continue
            line = getattr(ref, "line", 0) or getattr(decl, "line", 0) or 0
            _lend_span(ref)
            _check_typeref(
                ref,
                line,
                d_src,
                symbols,
                tparams,
                seen,
                supertype_of=getattr(decl, "name", None),
                refused=refused,
            )
            _check_supertype_arity(ref, line, d_src, symbols, seen)

    # ONE ERROR, ONE MESSAGE (Brian, 2026-09-03). `cross_module`'s TypeRef walk
    # reports E2103 for the same fact, so an undeclared type produced TWO
    # messages under the same code. This pass is the AUTHORITATIVE one (see the
    # module header) and runs first, so it PUBLISHES what it reported and the
    # other site declines a name already covered.
    #
    # `seen` is exactly the right payload — it already holds one
    # `(file, line, qualified-name)` tuple per report, for this pass's own
    # dedup — so nothing new is tracked. It is published HERE, at the end of
    # the walk, because this is the only scope holding `program`:
    # `_check_typeref` receives `t, line, src, symbols, tparams, seen` and
    # never the program. Recording from inside it referenced an undefined
    # `program` and raised NameError mid-pass, which SUPPRESSED the duplicate
    # by crashing rather than by declining — a green-looking result for the
    # wrong reason, caught by run_typecheck.sh reporting `analyze` 31 vs 29.
    # A plain assignment now that `Program._e2103_reported` is DECLARED. It was
    # a `setattr` in a try/except, which worked but hid the write from mypy —
    # the same invisibility that let `shared_eligible_types` and
    # `handle_guarantors` sit as undeclared attributes for as long as they did.
    program._e2103_reported = seen
    diagnose_backing_class_names(program, base_src, index)


# E2173 (Brian, 2026-10-30): a value-class-backed primitive is reached only by its own name
# — `number`, `complex`, `decimal128`, `opaque` — never by the class that implements it
# (`Number`, `Complex`, `Decimal128`, `Opaque`), in any type position: a declaration, a
# signature, a type argument, a CREATE, an IDENTITY. The one exception is the class's own
# PRIMITIVE body. A module's OWN type of one of those names is its own and is legal.
def _backing_names() -> frozenset:
    return primitives.value_class_backing_names() | frozenset({"Opaque"})


def _names_in(t):
    """Every type name a TypeRef spells, its arguments and element included."""
    if t is None:
        return
    name = getattr(t, "name", None)
    if name:
        yield t, name
    for p in getattr(t, "params", None) or ():
        yield from _names_in(p)
    yield from _names_in(getattr(t, "element", None))


def diagnose_backing_class_names(program: "Program", src: str = "", index=None) -> None:
    reporter = ces._ces
    if reporter is None:
        return
    backing = _backing_names()
    is_kernel = getattr(program, "module_name", None) == "ENVZN"
    own = set()
    if not is_kernel:
        for coll in ("classes", "structs", "unions", "enums", "interfaces", "groups"):
            own |= {getattr(d, "name", None) for d in (getattr(program, coll, None) or [])}
    index = index_for(program, index, src)

    def inside_itself(entry, name) -> bool:
        return any(getattr(d, "name", None) == name for d in entry.declaration_chain)

    def fire(entry, name, at, line) -> None:
        if name not in backing or name in own or (is_kernel and inside_itself(entry, name)):
            return
        reporter.report_fatal(
            2173,
            entry.source_file or src,
            line or 0,
            getattr(at, "col", 0) or 0,
            at=at,
            detail=f"`{name}` is how `{name.lower()}` is built; write `{name.lower()}`",
        )

    for entry, t, line in declared_type_slots(index):
        for ref, name in _names_in(t):
            fire(entry, name, ref, getattr(ref, "line", 0) or line)
    # The primitives themselves, by their own names: `number`, `complex`, `decimal128`,
    # `opaque`. A primitive is a value — it is given one (`number x = 0`), never
    # CREATEd. A bare `CREATE()` into such a slot reached the backing class's INIT
    # without naming it, so E2173 never saw it: `number x := CREATE()` compiled, and
    # `complex x := CREATE()` failed only because Complex's INIT takes arguments
    # (E2057). The parser fills a bare CREATE's class from the slot's written type,
    # so the primitive's name is what arrives here (Brian, 2026-11-30).
    by_primitive = {b.lower(): b for b in backing}

    def inside_own_body(entry, cls) -> bool:
        """In the backing class's own body: the class itself, or the host a consumer
        declares for its generic-method instances (`opaque[T]->wrap` instanced in a
        module), which carries `template_id = "ENVZN:<Class>"` (templates/methods.host)."""
        return any(
            getattr(d, "name", None) == cls or getattr(d, "template_id", None) == f"ENVZN:{cls}"
            for d in entry.declaration_chain
        )

    for entry in index.nodes_of_kind(("CreateExpr", "IdentityExpr")):
        n = entry.node
        name = (
            getattr(n, "class_name", None)
            if entry.kind == "CreateExpr"
            else getattr(n, "subject_name", None)
        )
        if (
            entry.kind == "CreateExpr"
            and name in by_primitive
            and name not in own
            and not inside_own_body(entry, by_primitive[name])
        ):
            # (Only the kernel declares a primitive's own body, so "inside itself" needs
            # no kernel test — and `program.module_name` is not "ENVZN" at this pass.)
            reporter.report_fatal(
                2173,
                entry.source_file or src,
                getattr(n, "line", 0) or 0,
                getattr(n, "col", 0) or 0,
                at=n,
                situation="create_primitive",
                detail=f"`{name}` is a value, not a class: give it one "
                f"(`{name} x = …`) instead of CREATE",
            )
            continue
        if name:
            fire(entry, name, n, getattr(n, "line", 0))
        for ta in getattr(n, "type_args", None) or ():
            for ref, tname in _names_in(ta):
                fire(entry, tname, ref, getattr(ref, "line", 0) or getattr(n, "line", 0))


def _check_type_arg_arity(t, name: str, line: int, src: str, symbols, seen: set) -> None:
    """E2133 (situation `type_reference`) — a parametric type must be spelled
    with exactly the number of type arguments it declares.

    THE POSITION NOTHING CHECKED. The universal call-site checker (2026-09-01)
    made every call and CREATE prove its name, arity and argument types. A TYPE
    REFERENCE was not in that set, so a wrong count was carried all the way to
    the backend and surfaced as clang's "too few template arguments for class
    template 'Dictionary'", pointing at an emitted header the developer never
    wrote. Measured 2026-09-02: `Array[int32, int32]`, `Array[]`,
    `Stack[int32, String]` and `Dictionary[String, int32]` (three params
    declared, two supplied) every one of them reached clang.

    `symbols.parametric` is the name -> declared-type-param-list map, populated
    for dependency declarations as well as local ones, so a module gets the
    kernel's `Array`/`Dictionary` arities without re-deriving them.

    DELIBERATELY SILENT ON ZERO ARGUMENTS. A bare `Array` with no brackets and
    an `Array[]` both arrive here with `params == []`, and the two are not
    distinguishable on the node; a parametric name may also appear bare inside
    its own declaring body. Firing on the empty case would reject legitimate
    self-reference, so this checks only a NON-EMPTY, WRONG-LENGTH list. The
    zero case stays uncovered rather than risk a false positive on correct
    kernel code."""
    declared = (getattr(symbols, "parametric", None) or {}).get(name)
    if not declared:
        return
    supplied = list(getattr(t, "params", None) or [])
    _check_fixed_array_args(name, supplied, src, line, seen)
    if not supplied or len(supplied) == len(declared):
        return
    key = (src, line, name, len(supplied), "arity")
    if key in seen:
        return
    seen.add(key)
    detail = (
        f"`{name}` declares {len(declared)} type "
        f"parameter{'s' if len(declared) != 1 else ''} "
        f"({', '.join(declared)}) but {len(supplied)} "
        f"{'was' if len(supplied) == 1 else 'were'} supplied."
    )
    if ces._ces:
        from compiler.common.ces import RecoverableError

        try:
            ces._ces.report_error(
                2133,
                src,
                line,
                getattr(t, "col", 0) or 0,
                detail=detail,
                situation="type_reference",
                at=t,
            )
        except RecoverableError:
            pass
    else:
        raise ValueError(f"line {line}: E2133 — {detail}")


def _check_fixed_array_args(name, supplied, src, line, seen) -> None:
    """E2171 — a fixed-size array (`T[N]`, `T[3,4]`) as a type argument. Its
    extents are part of its type and inline in its storage, and an instance name
    has no slot for them, so no instance is made; before this check the template's
    use reached clang as an undeclared identifier. A runtime-shape array (`T[]`,
    `T[N+]`, `T[,]`) is a legal argument."""
    for a in supplied:
        fixed = getattr(a, "fixed_dims", None) or (
            getattr(a, "is_ndarray", False) and getattr(a, "nd_dims", None)
        )
        if not fixed:
            continue
        key = (src, line, name, getattr(a, "col", 0) or 0, "fixed")
        if key in seen:
            continue
        seen.add(key)
        detail = (
            f"`{name}` is given a fixed-size array argument; convert it to a "
            f"runtime-shape array (`INTO T[]` or `INTO T[,]`) and instantiate "
            f"over that"
        )
        if ces._ces:
            from compiler.common.ces import RecoverableError

            try:
                ces._ces.report_error(
                    2171, src, line, getattr(a, "col", 0) or 0, detail=detail, at=a
                )
            except RecoverableError:
                pass
        else:
            raise ValueError(f"line {line}: E2171 — {detail}")


def _lend_span(ref) -> None:
    """A supertype's type ARGUMENTS are built without a span of their own; give
    each the supertype's, so a diagnostic about one of them carries a caret
    (spans protocol) instead of `:0`."""
    for p in getattr(ref, "params", None) or []:
        if not getattr(p, "line", 0):
            for f in ("line", "col", "end_line", "end_col"):
                if hasattr(p, f) and getattr(ref, f, None):
                    setattr(p, f, getattr(ref, f))
        _lend_span(p)


def _check_supertype_arity(ref, line: int, src: str, symbols, seen: set) -> None:
    """E2133 for a generic supertype given the wrong number of type arguments,
    ZERO included. `_check_type_arg_arity` stays silent on zero because a bare
    parametric name may legally refer to its own declaration inside its body; a
    supertype never does, so `EXTENDS LinkedList` is as wrong as
    `EXTENDS LinkedList[int32, int32]`, and both reached clang."""
    name = getattr(ref, "name", "")
    declared = (getattr(symbols, "parametric", None) or {}).get(name)
    if not declared:
        return
    supplied = list(getattr(ref, "params", None) or [])
    if len(supplied) == len(declared):
        return
    ns = getattr(ref, "namespace", None)
    written = f"{ns}::{name}" if ns else name
    key = (src, line, name, len(supplied), "arity")
    if key in seen:
        return
    seen.add(key)
    detail = (
        f"`{written}` declares {len(declared)} type "
        f"parameter{'s' if len(declared) != 1 else ''} "
        f"({', '.join(declared)}) but {len(supplied)} "
        f"{'was' if len(supplied) == 1 else 'were'} supplied. A supertype is "
        f"written in full: the template form `{written}[{', '.join(declared)}]` "
        f"or a concrete instantiation such as `{written}[String]`."
    )
    if ces._ces:
        from compiler.common.ces import RecoverableError

        try:
            ces._ces.report_error(
                2133,
                src,
                line,
                getattr(ref, "col", 0) or 0,
                detail=detail,
                situation="type_reference",
                at=ref,
            )
        except RecoverableError:
            pass
    else:
        raise ValueError(f"line {line}: E2133 — {detail}")


def _check_typeref(
    t,
    line: int,
    src: str,
    symbols,
    tparams: "set | frozenset",
    seen: set,
    supertype_of: str | None = None,
    refused: "frozenset[int]" = frozenset(),
) -> None:
    """Check one TypeRef + recurse into its template params (innermost first).

    `refused` is the node ids of the TypeRefs the `resolve_names` prepare could not
    resolve (Phase 8 of 11, step 7): a node names nothing exactly when it is there,
    so this check and the resolver cannot disagree about what a name means."""
    if t is None:
        return
    for p in getattr(t, "params", None) or []:
        _check_typeref(p, line, src, symbols, tparams, seen, supertype_of, refused)
    name = getattr(t, "name", "")
    if not name or name in tparams:
        return
    # DEAD-CANDIDATE 2026-10-27 (Phase 8 step 7) — the decision re-derived what a
    # name means beside the resolver; the prepare's refusals decide now. Remove
    # after a clean full-suite run.
    # if name_resolves(name, getattr(t, "namespace", None), symbols):
    #     _check_type_arg_arity(t, name, line, src, symbols, seen)
    #     return
    if getattr(t, "nid", None) not in refused:
        _check_type_arg_arity(t, name, line, src, symbols, seen)
        return
    ns = getattr(t, "namespace", None)
    qualified = f"{ns}::{name}" if ns else name
    key = (src, line, qualified)
    if key in seen:
        return
    seen.add(key)
    if ces._ces:
        from compiler.common.ces import RecoverableError

        if ns == "ENVZN":
            # The kernel is always in scope; the question is only the name.
            detail = (
                f"type {qualified!r}: the kernel (ENVZN) declares no type "
                f"{name!r} — check the spelling."
            )
        elif supertype_of and not ns and t is not None and not getattr(t, "params", None):
            # A type ARGUMENT of a supertype naming nothing: almost always a type
            # parameter the class never declared (`CLASS Sub EXTENDS LinkedList[T]`).
            detail = (
                f"`{name}` is not a type parameter of `{supertype_of}` and names "
                f"no declared type. For the template form declare it: "
                f"`TEMPLATE: GIVEN TYPE {name} IS ...` above `CLASS "
                f"{supertype_of}[{name}]`; for a concrete instantiation name the "
                f"type (`LinkedList[String]`)."
            )
        else:
            detail = f"type {qualified!r} resolves to no in-scope type" + (
                f" — is dependency {ns!r} built and declared in this module's manifest?"
                if ns
                else " — check the spelling and that its module is a declared dependency."
            )
        try:
            # SPANS PROTOCOL: `at=t` puts the caret on the type NAME. This
            # passed col 0 and no node, so the authoritative "type not found"
            # was the one WITHOUT a caret while the duplicate downstream had
            # one — the reader got the worse rendering of the two.
            ces._ces.report_error(2103, src, line, getattr(t, "col", 0) or 0, detail=detail, at=t)
        except RecoverableError:
            pass
    else:
        # Pass-unit harness path (no live CES): surface the code as a raise
        # so the test harness can pluck the `E2103` token.
        raise ValueError(f"line {line}: E2103 — undefined type {qualified!r}")


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before the
# node index (Phase 7 step 4): the per-class loop in diagnose_undefined_types and
# its statement walk. Replaced by the index's declaration slots; remove after a
# clean full-suite run.
# for c in program.classes:
#     c_src = getattr(c, "source_file", "") or base_src
#     for f in (getattr(c, "fields", []) or []):
#         _check_typeref(f.type, getattr(f, "line", 0), c_src,
#                        symbols, tparams, seen)
#     all_inits = ([c.init] if c.init is not None else []) + list(
#         getattr(c, "extra_inits", []) or [])
#     for init in all_inits:
#         _check_signature(init, c_src, symbols, tparams, seen)
#         _check_body(init.body or [], c_src, symbols, tparams, seen)
#     for m in c.methods:
#         _check_signature(m, c_src, symbols, tparams, seen)
#         _check_body(m.body or [], c_src, symbols, tparams, seen)
#
# def _check_body(stmts, src: str, symbols, tparams: set, seen: set) -> None:
#     if not stmts:
#         return
#     for s in stmts:
#         _check_stmt(s, src, symbols, tparams, seen)
#
#
# def _check_stmt(s, src: str, symbols, tparams: set, seen: set) -> None:
#     if isinstance(s, VarDecl):
#         _check_typeref(s.type, getattr(s, "line", 0), src,
#                        symbols, tparams, seen)
#     for attr in ("body", "then_body", "else_body", "stmts", "block",
#                  "try_body", "finally_body"):
#         v = getattr(s, attr, None)
#         if isinstance(v, list):
#             _check_body(v, src, symbols, tparams, seen)
#     if isinstance(s, IfStmt):
#         if s.if_clause is not None:
#             _check_body(s.if_clause.body or [], src, symbols, tparams, seen)
#         for ec in (s.elif_clauses or []):
#             _check_body(ec.body or [], src, symbols, tparams, seen)
#         if s.else_body:
#             _check_body(s.else_body, src, symbols, tparams, seen)
#     if isinstance(s, MatchStmt):
#         for arm in (getattr(s, "when_clauses", None) or []):
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _check_body(body, src, symbols, tparams, seen)
#
# def _check_signature(m, src: str, symbols, tparams: set, seen: set) -> None:
#     line = getattr(m, "line", 0)
#     for p in (getattr(m, "params", []) or []):
#         _check_typeref(p.type, getattr(p, "line", 0) or line, src,
#                        symbols, tparams, seen)
#     rt = getattr(m, "return_type", None)
#     if rt is not None:
#         _check_typeref(rt, line, src, symbols, tparams, seen)
#     for er in (getattr(m, "extra_returns", []) or []):
#         _check_typeref(er.type, line, src, symbols, tparams, seen)
