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
    """Does:    tests whether a bare type name resolves to anything known: a builtin type name,
             a declared class, interface, struct, enum, group or union (bare, or in the
             named module), a FOREIGN_TYPE BIND handle, or a class's PRIVATE nested ENUM or
             STRUCT.
    When:    template_qualifier_diagnostics (the E2114 guard), call_type_arg_diagnostics,
             group_diagnostics and recovery_diagnostics; tests/test_undefined_type.py. This
             module's own check now reads the resolver's refusals instead.
    Expects: name: a bare type name, possibly "" or "?". namespace: its module qualifier, or
             None. symbols: the symbol tables, or None.
    Returns: True when it resolves, and for "" or "?" (the multi-assign placeholder); False
             otherwise, and for any non-builtin name when symbols is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Template type parameters in scope are NOT considered: a caller inside a templated body
    handles those itself. FOREIGN_TYPE handles live in `foreign_type_names`, not the
    declared-type tables (nor `foreign_types`, which holds only handles that declare fields).
    PRIVATE nested types are not hoisted into the flat tables, which is the privacy boundary;
    any bare nested-type name is accepted (an over-approximation).
    """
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
        return True  # that module's declaration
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


def diagnose_undefined_types(program: "Program", src: str = "", index=None) -> None:
    """Does:    reports E2103 for every declaration-position type and supertype that names no
             in-scope type, with E2133 / E2171 for a wrong type-argument list, then runs the
             E2173 check.
    When:    the analyzer pipeline's `undefined_type` pass (pipeline_definition), the
             AUTHORITATIVE "type not found"; tests (test_undefined_type, test_resolve_names,
             test_type_param_scope, test_module_family_reach).
    Expects: program: the analyzed Program. src: its source file, the fallback. index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the program's names, through ensure_names_resolved; supertype type arguments'
             spans, through _lend_span; `program._e2103_reported`, the set of reports, which
             cross_module's walk reads to decline a duplicate.
    Fails:   does nothing when the program has no symbol tables.
    Errors:  E2103, E2133 and E2171 per site, each continuing; E2173 through
             diagnose_backing_class_names, fatal. With no CES engine, a ValueError at the
             first finding.

    Every declaration-position TypeRef comes off the shared node index. The
    walk this replaced followed fields, INIT/method signatures and a hand-picked list of
    statement fields, so a type spelled in a RECOVER arm, a MATCH `NONE`/`DEFAULT` body, a
    CONVERSIONS operator, CLEANUP, an interface signature or a multi-assign slot was never
    asked whether it exists. FOREIGN declarations and FOREIGN_TYPE field lists are left out:
    their types are C-side, owned by the BIND checks. A type parameter is legal only inside
    the declaration whose `GIVEN` binds it. Supertypes were never
    walked, so `EXTENDS ENVZN::NoSuchList[T]` built without a word and a wrong argument count
    reached clang. ONE ERROR, ONE MESSAGE: this pass publishes what it
    reported, so cross_module's walk does not report E2103 a second time.
    """
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    base_src = getattr(program, "source_file", "") or src
    # Dedup: one report per (file, line, qualified-name) — the same unresolved
    # type can reach the walk from several declaration slots.
    seen: set = set()

    # Every declaration-position TypeRef, read off the shared node index. The
    # walk this replaces followed fields, INIT/method signatures and a
    # hand-picked list of statement fields, so a type spelled in a
    # CATCH/RECOVER arm, a MATCH `NONE`/`DEFAULT` body, a CONVERSIONS operator,
    # CLEANUP, an interface signature or a multi-assign slot was never asked
    # whether it exists. FOREIGN declarations and FOREIGN_TYPE field lists are
    # left out: their types are C-side, owned by the BIND checks (a bodyless
    # handle such as `FOREIGN_TYPE BIND (struct sockaddr *) SockAddr` is named
    # only there, and is no entry in the type tables).
    index = index_for(program, index, base_src)
    ensure_names_resolved(program, index)
    # The names the resolve-names prepare refused — the
    # decision this check reports. Node ids, as the prepare recorded them.
    refused = frozenset(getattr(program, "declared_type_refusals", None) or ())
    for entry, t, line in declared_type_slots(index):
        # A type parameter is legal only inside the declaration whose `GIVEN`
        # binds it — the slot's own enclosing CLASS / INTERFACE / STRUCT / generic
        # METHOD, whatever the parameter is named.
        _check_typeref(
            t,
            line,
            entry.source_file or base_src,
            symbols,
            type_params_in_scope(entry),
            seen,
            refused=refused,
        )

    # SUPERTYPES. An EXTENDS / IMPLEMENTS name is a type reference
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

    # ONE ERROR, ONE MESSAGE. `cross_module`'s TypeRef walk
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


# E2173: a value-class-backed primitive is reached only by its own name
# — `number`, `complex`, `decimal128`, `opaque` — never by the class that implements it
# (`Number`, `Complex`, `Decimal128`, `Opaque`), in any type position: a declaration, a
# signature, a type argument, a CREATE, an IDENTITY. The one exception is the class's own
# PRIMITIVE body. A module's OWN type of one of those names is its own and is legal.
def _backing_names() -> frozenset:
    """Does:    lists the class names that implement a value-class-backed primitive.
    When:    diagnose_backing_class_names.
    Expects: nothing.
    Returns: primitives.value_class_backing_names() plus `Opaque`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return primitives.value_class_backing_names() | frozenset({"Opaque"})


def _names_in(t):
    """Does:    yields every type name a TypeRef spells, its arguments and element included.
    When:    diagnose_backing_class_names, over each declared type and type argument.
    Expects: t: a TypeRef, or None.
    Returns: a generator of (TypeRef, name) pairs; nothing for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return
    name = getattr(t, "name", None)
    if name:
        yield t, name
    for p in getattr(t, "params", None) or ():
        yield from _names_in(p)
    yield from _names_in(getattr(t, "element", None))


def diagnose_backing_class_names(program: "Program", src: str = "", index=None) -> None:
    """Does:    reports E2173 where a value-class-backed primitive is reached by its backing
             class's name (`Number`, `Complex`, `Decimal128`, `Opaque`) instead of its own
             (`number`, …), or where any primitive is CREATEd (`int32 x = CREATE()`).
    When:    diagnose_undefined_types, at its end.
    Expects: program: the analyzed Program. src: its source file, the fallback. index: the
             node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. A module's OWN type of one of those names is its
             own and legal, as is the name inside the class's own body in the kernel.
    Errors:  E2173, fatal, so the build fails.

    The rule covers every type position — a declaration, a signature, a
    type argument, a CREATE, an IDENTITY. A primitive is a value, given one (`number x = 0`),
    never CREATEd: a bare `CREATE()` into such a slot reached the backing class's INIT
    without naming it, so `number x := CREATE()` compiled. The parser
    fills a bare CREATE's class from the slot's written type, so the primitive's name is what
    arrives here.
    """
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
        """Does:    tests whether a node sits inside a declaration of the given name.
        When:    fire, for the kernel's exemption.
        Expects: entry: an indexed node. name: a backing class's name.
        Returns: True when any enclosing declaration has that name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return any(getattr(d, "name", None) == name for d in entry.declaration_chain)

    def fire(entry, name, at, line) -> None:
        """Does:    reports E2173 for one use of a backing class's name, unless it is exempt.
        When:    diagnose_backing_class_names, for each declared type name, CREATE / IDENTITY
                 name and type argument.
        Expects: entry: the indexed node. name: the type name used. at: the node to span. line:
                 its line.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing for a name that is not a backing name, a module's own type of that
                 name, or a use inside the class itself in the kernel.
        Errors:  E2173, fatal, so the build fails.
        """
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
    # `opaque`, and every other primitive. A primitive is a value — it is given one
    # (`number x = 0`), never CREATEd. A bare `CREATE()` into such a slot reached the backing class's INIT
    # without naming it, so E2173 never saw it: `number x := CREATE()` compiled, and
    # `complex x := CREATE()` failed only because Complex's INIT takes arguments
    # (E2057). The parser fills a bare CREATE's class from the slot's written type,
    # so the primitive's name is what arrives here.
    by_primitive = {b.lower(): b for b in backing}

    def inside_own_body(entry, cls) -> bool:
        """Does:    tests whether a node sits in the backing class's own body: the class itself,
                 or the host a consumer declares for its generic-method instances.
        When:    diagnose_backing_class_names, before reporting a CREATE of a primitive.
        Expects: entry: an indexed node. cls: the backing class's name.
        Returns: True when an enclosing declaration is named cls or carries
                 `template_id = "ENVZN:<cls>"` (`opaque[T]->wrap` instanced in a module,
                 templates/methods.host).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
        # Any other primitive (`int32 x = CREATE()`) is a value with no class behind it
        # at all; the bare CREATE took the slot's type as its class and reached emit.
        plain_primitive = (
            entry.kind == "CreateExpr"
            and bool(name)
            and name not in by_primitive
            and name not in own
            and primitives.is_primitive(primitives.canonical(name) or name)
        )
        if plain_primitive or (
            entry.kind == "CreateExpr"
            and name in by_primitive
            and name not in own
            and not inside_own_body(entry, by_primitive[name])
        ):
            # (Only the kernel declares a primitive's own body, so "inside itself" needs
            # no kernel test — and `program.module_name` is not "ENVZN" at this pass.)
            # A bare CREATE into an N-D array slot arrives here too: the parser fills its
            # class from the element type. Such an array is built by its declaration.
            slot = entry.parent if entry.field_name == "init" else None
            nd_slot = type(slot).__name__ == "VarDecl" and bool(
                getattr(getattr(slot, "type", None), "is_ndarray", False)
            )
            if plain_primitive and nd_slot:
                situation = "create_nd_array"
                detail = (
                    f"an N-D array of `{name}` is built by its declaration: write its "
                    f"dimensions in the type (`{name}[2, 3] {getattr(slot, 'name', 'g')}`) and drop the CREATE"
                )
            else:
                situation = "create_primitive"
                detail = (
                    f"`{name}` is a value, not a class: give it one "
                    f"(`{name} x = …`) instead of CREATE"
                )
            reporter.report_fatal(
                2173,
                entry.source_file or src,
                getattr(n, "line", 0) or 0,
                getattr(n, "col", 0) or 0,
                at=n,
                situation=situation,
                detail=detail,
            )
            continue
        if name:
            fire(entry, name, n, getattr(n, "line", 0))
        for ta in getattr(n, "type_args", None) or ():
            for ref, tname in _names_in(ta):
                fire(entry, tname, ref, getattr(ref, "line", 0) or getattr(n, "line", 0))


def _check_type_arg_arity(t, name: str, line: int, src: str, symbols, seen: set) -> None:
    """Does:    reports E2133 (situation `type_reference`) when a parametric type is given a
             non-empty list of the wrong number of type arguments, after checking each
             argument for a fixed-size array.
    When:    _check_typeref, for each type that resolves.
    Expects: t: the TypeRef. name: its name. line, src: the location. symbols: the symbol
             tables. seen: the dedup set.
    Returns: nothing.
    Mutates: seen, one key per report.
    Fails:   does nothing for a name that is not parametric, an empty list, or a site already
             reported.
    Errors:  E2133, continuing; E2171 through _check_fixed_array_args. With no CES engine, a
             ValueError naming the code.

    THE POSITION NOTHING CHECKED. The universal call-site checker made every call
    and CREATE prove its name, arity and argument types; a TYPE REFERENCE was not in that set,
    so a wrong count surfaced as clang's "too few template arguments for class template
    'Dictionary'": `Array[int32, int32]`, `Array[]`,
    `Stack[int32, String]` and `Dictionary[String, int32]` every one reached clang.
    `symbols.parametric` carries dependency arities too. DELIBERATELY SILENT ON ZERO
    ARGUMENTS: a bare `Array` and an `Array[]` both arrive with `params == []`, and a
    parametric name may appear bare inside its own declaring body, so the zero case stays
    uncovered rather than risk a false positive on correct kernel code.
    """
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
    """Does:    reports E2171 for each fixed-size array (`T[N]`, `T[3,4]`) given as a type
             argument.
    When:    _check_type_arg_arity, for each parametric type.
    Expects: name: the template's name. supplied: its type arguments. src, line: the
             location. seen: the dedup set.
    Returns: nothing.
    Mutates: seen, one key per report.
    Fails:   does nothing for a runtime-shape argument (`T[]`, `T[N+]`, `T[,]`), which is
             legal, or a site already reported.
    Errors:  E2171, continuing. With no CES engine, a ValueError naming E2171.

    A fixed array's extents are part of its type and inline in its storage, and an instance
    name has no slot for them, so no instance is made; before this check the template's use
    reached clang as an undeclared identifier.
    """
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
    """Does:    gives a supertype's type arguments the supertype's span, recursively.
    When:    diagnose_undefined_types, before checking each supertype.
    Expects: ref: a supertype TypeRef.
    Returns: nothing.
    Mutates: each argument with no line of its own: its line, col, end_line and end_col.
    Fails:   never.
    Errors:  never.

    The arguments are built without a span, so a diagnostic about one would otherwise render
    as `:0` with no caret (spans protocol).
    """
    for p in getattr(ref, "params", None) or []:
        if not getattr(p, "line", 0):
            for f in ("line", "col", "end_line", "end_col"):
                if hasattr(p, f) and getattr(ref, f, None):
                    setattr(p, f, getattr(ref, f))
        _lend_span(p)


def _check_supertype_arity(ref, line: int, src: str, symbols, seen: set) -> None:
    """Does:    reports E2133 for a generic supertype given the wrong number of type
             arguments, ZERO included.
    When:    diagnose_undefined_types, for each EXTENDS / IMPLEMENTS reference.
    Expects: ref: the supertype TypeRef. line, src: the location. symbols: the symbol tables.
             seen: the dedup set.
    Returns: nothing.
    Mutates: seen, one key per report.
    Fails:   does nothing for a supertype that is not parametric, a right count, or a site
             already reported.
    Errors:  E2133 (situation `type_reference`), continuing. With no CES engine, a ValueError
             naming E2133.

    _check_type_arg_arity stays silent on zero because a bare parametric name may refer to its
    own declaration inside its body; a supertype never does, so `EXTENDS LinkedList` is as
    wrong as `EXTENDS LinkedList[int32, int32]`, and both reached clang.
    """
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


# Type names a C, C++ or Java programmer reaches for, and the Envzn spelling of each.
# `int`, `char` and `float` are absent on purpose: they are Envzn spellings too.
_FOREIGN_SPELLINGS = {
    "bool": "boolean",
    "long": "int64",
    "short": "int16",
    "double": "float64",
    "string": "String",
    "size_t": "uint64",
    "int8_t": "int8",
    "int16_t": "int16",
    "int32_t": "int32",
    "int64_t": "int64",
    "uint8_t": "uint8",
    "uint16_t": "uint16",
    "uint32_t": "uint32",
    "uint64_t": "uint64",
}


def foreign_spelling_hint(t, at_bind: bool = False):
    """Does:    names the Envzn spelling of a C/C++ type name and builds its detail and fix-it.
    When:    _check_typeref, for an unresolved name; foreign_bind_diagnostics, for a FOREIGN
             BIND parameter or return type that cannot cross the boundary.
    Expects: t: a TypeRef, or None. at_bind: True inside a FOREIGN BIND, where `size_t` is
             written `C.size_t` (the C type itself) rather than `uint64`.
    Returns: (detail, fix) when t's bare name is a C/C++ spelling, the fix None when t carries
             no position; None otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(t, "name", None)
    if not name or "::" in name or name not in _FOREIGN_SPELLINGS:
        return None
    envzn = "C.size_t" if (at_bind and name == "size_t") else _FOREIGN_SPELLINGS[name]
    detail = f"`{name}` is C/C++ — write `{envzn}`" + (
        " (`C.size_t` at a FOREIGN BIND)" if name == "size_t" and not at_bind else ""
    )
    return detail, _foreign_spelling_fix(t, envzn)


def _foreign_spelling_fix(t, envzn: str):
    """Does:    builds the fix-it that rewrites a foreign type spelling as its Envzn name.
    When:    _check_typeref, for an unresolved name in _FOREIGN_SPELLINGS.
    Expects: t: the TypeRef, whose `line` / `col` start at the name. envzn: the Envzn name.
    Returns: a FixIt over the name alone (an array suffix or type arguments stay put), or
             None when the TypeRef carries no position.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.fixits import FixIt, FixSpan

    line, col = getattr(t, "line", 0) or 0, getattr(t, "col", 0) or 0
    if not line or not col:
        return None
    span = FixSpan(line, col, line, col + len(t.name))
    return FixIt(span=span, replacement=envzn, title=f"replace `{t.name}` with")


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
    """Does:    reports E2103 for a TypeRef the resolver refused, after checking its type
             arguments the same way, innermost first; a resolved one gets the arity check.
    When:    diagnose_undefined_types, for each declared type and supertype; itself, for each
             type argument.
    Expects: t: a TypeRef, or None. line, src: the location. symbols: the symbol tables.
             tparams: the type parameter names in scope. seen: the dedup set. supertype_of:
             the declaring class's name when t is a supertype, else None. refused: the node
             ids the resolve_names prepare could not resolve.
    Returns: nothing.
    Mutates: seen, one `(file, line, qualified-name)` key per E2103.
    Fails:   does nothing for None, a nameless type, a type parameter in scope, or a site
             already reported.
    Errors:  E2103, continuing; its detail names a kernel misspelling, an undeclared type
             parameter in a supertype, or a missing dependency; a C/C++ spelling
             (`bool`, `double`, `size_t`, …) gets situation foreign_spelling, its Envzn name
             and a fix-it. E2133 / E2171 through
             _check_type_arg_arity. With no CES engine, a ValueError naming the code.

    A node names nothing exactly when its id is in `refused`, so this
    check and the resolver cannot disagree about what a name means. `at=t` puts the caret on
    the type name: without it, the authoritative report was the one without a caret.
    """
    if t is None:
        return
    for p in getattr(t, "params", None) or []:
        _check_typeref(p, line, src, symbols, tparams, seen, supertype_of, refused)
    name = getattr(t, "name", "")
    if not name or name in tparams:
        return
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
        elif not ns and name in _FOREIGN_SPELLINGS:
            detail, fix = foreign_spelling_hint(t) or ("", None)
            try:
                ces._ces.report_error(
                    2103,
                    src,
                    line,
                    getattr(t, "col", 0) or 0,
                    detail=detail,
                    at=t,
                    situation="foreign_spelling",
                    fix=fix,
                )
            except RecoverableError:
                pass
            return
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
