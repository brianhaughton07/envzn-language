# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/template_qualifier_diagnostics.py — V1 Part I template qualifier
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.template_qualifier_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Analyzer-side checks for V1 Part I template qualifier expressions
#   (`TEMPLATE: GIVEN TYPE T IS <atoms>:` preamble required above every
#   templated CLASS). Two passes:
#
#     validate_qualifier_definitions(program, ctx)
#       — every templated CLASS must carry a qualifier (E2110)
#       — every atom name must resolve (E2111)
#       — EXCEPT only legal on GROUP / PRIMITIVE (E2112)
#       — EXCEPT members must be real members (E2113)
#
#     validate_qualifier_instantiations(program, ctx)
#       — every `Foo[X]` instantiation: X satisfies Foo's qualifier (E2114)
#
#   Gated to `language_version == "2.0"` via the pass.gate at registration
#   time in analyze/pipeline_definition.build_pipeline.
#
#   `PRIMITIVE` is a reserved built-in atom meaning "any type for which
#   `primitives.is_primitive(name)` is True" — the kernel's canonical
#   primitive registry. EXCEPT-after-PRIMITIVE narrows that set.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.template_qualifier_diagnostics — V1 Part I analyzer checks for
the `TEMPLATE: GIVEN ...:` qualifier preamble (CONSTITUTION template
qualifier section).

Codes raised:
  E2110  templated CLASS missing required qualifier (definition site)
  E2111  qualifier names unknown type / interface / group (definition site)
  E2112  EXCEPT clause used on non-group constraint atom (definition site)
  E2113  EXCEPT member is not in the named group / PRIMITIVE (definition)
  E2114  template instantiation type-arg violates qualifier (use site)

Both passes are gated behind `language_version == "2.0"` at registration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.common import template_names

from compiler.common import ces
from compiler.common import primitives
from compiler.common import ast_nodes as ast
from compiler.analyze.undefined_type_diagnostics import name_resolves
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.analyze.group_diagnostics import group_members
from compiler.analyze.control_flow_scope import declared_type_slots, index_for, type_params_in_scope

from compiler.common.ast_nodes import (
    ConstraintAtom,
    ConstraintConjunction,
    Qualifier,
    TypeConstraint,
    TypeRef,
)
from compiler.common.supertype_edges import class_interface_refs, qualified_edge_name
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk(s) below: VarDecl, IfStmt, MatchStmt, CreateExpr,
# and `import dataclasses as _dc`

if TYPE_CHECKING:
    from compiler.common.ast_nodes import (
        Program,
        ClassDecl,
        TypeConstraint,
        ConstraintAtom,
        TypeRef,
    )


# Reserved built-in meta-category atom names — not user-defined GROUPs.
#   PRIMITIVE  — any type for which `primitives.is_primitive` is True.
#   CLASS      — any reference type: a class, an abstract class or an interface
#                (the implementer set for self-referential interfaces like
#                Equatable, where primitives use built-in `==`).
#   BLITTABLE  — any true-POD / value-copyable type (the computed
#                `symbols.blittable_types` closure). EXCEPT-narrowable.
#   FOREIGN_TYPE — any type declared by `FOREIGN_TYPE BIND` (a typed C handle). KERNEL-ONLY (E2158): only `opaque`'s statics write it, so a user template can never hold a raw C pointer in a field (E3037).
_PRIMITIVE_ATOM = "PRIMITIVE"
_CLASS_ATOM = "CLASS"
_BLITTABLE_ATOM = "BLITTABLE"
_FOREIGN_TYPE_ATOM = "FOREIGN_TYPE"
#   ARRAY      — any runtime-shape array (`T[]`, `T[N+]`, `T[,]`), the category
#                `WHEN T IS ARRAY` tests. An array satisfies THIS atom and no other:
#                it is never a PRIMITIVE, a primitive name, BLITTABLE, a group member
#                or an interface its element type would satisfy (Brian, 2026-11-21,
#                gh #587) — a template that holds arrays says so.
_ARRAY_ATOM = "ARRAY"

# Value-semantic interfaces that primitives and STRUCTs satisfy intrinsically
# without an explicit IMPLEMENTS clause: §4 primitives carry no methods (so
# they can't IMPLEMENT anything) yet have built-in `==` / `<` / hashing and
# are trivially copyable; §10.4 STRUCTs can't IMPLEMENT yet are value-copyable
# (a member-wise / by-value clone). A qualifier atom naming one of these
# interfaces must therefore accept the corresponding value type. Primitives
# cover the comparison/hash/copy quartet; STRUCTs cover only copyability
# (a struct's fields aren't guaranteed equatable/hashable/comparable).
_PRIMITIVE_VALUE_INTERFACES = frozenset({"Hashable", "Equatable", "Comparable", "Cloneable"})
_STRUCT_VALUE_INTERFACES = frozenset({"Cloneable"})


def _report(
    code: int, src: str, line: int, msg: str, *, at=None, detail: str | None = None
) -> None:
    """Route a diagnostic through CES when live; raise ValueError so the
    pass-unit harness can pluck out the `E<code>` token regardless.

    `at` is the AST node the diagnostic POINTS AT (#15 spans protocol). The
    reporter reads its range, so the rendered location carries a column and a
    caret instead of the bare `file:line:0` point. `detail` is the per-site
    dynamic context printed beneath the location — without it the user is shown
    the static catalog prose ALONE, which for E2114 names neither the template,
    nor the offending type argument, nor the constraint it failed. That was the
    live failure: a kernel build reported

        error [E2114] ... at .../DataValue.ev:61:0

    on a line holding `INTERNAL Array[DataValue] arrayValue`, and told the
    reader nothing about which of the two collection fields on that declaration
    was wrong or why.

    Both default to None, so the E2110–E2113 definition-site callers below are
    byte-identical to before. THIS FILE IS NOT SPAN-COMPLETE just because CHECK
    A of `run_span_census.sh` stops listing this line: the census counts
    reporter CALL SITES, and this one wrapper serves five codes. Only E2114 is
    migrated here; E2110–E2113 still report a point.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0, detail=detail, at=at)
    raise ValueError(f"line {line}: E{code} — {msg}")


# ── E2146  a forwarded type parameter must satisfy its destination slot ──────


# Kind claims, not contract lists — see `_satisfies`.
_META_ATOMS = frozenset({"PRIMITIVE", "BLITTABLE", "CLASS", "FOREIGN_TYPE", "ARRAY"})


def _alt_atom_names(alt) -> frozenset:
    """The BARE atom names of one AND-conjunction.

    Bare, because an atom may or may not carry its arguments (`Equatable` vs
    `Equatable[K]`) and the ARGUMENT is not what this comparison is about — the
    question is which contracts the parameter is known to satisfy. EXCEPT lists
    are likewise ignored: they narrow a set, and narrowing on either side cannot
    turn a satisfied constraint into an unsatisfied one for the atoms we compare.
    """
    return frozenset(
        template_names.declaration_key(str(getattr(a, "name", "")))  # M1: an instance stays whole
        for a in (getattr(alt, "atoms", None) or [])
        if getattr(a, "name", None)
    )


def _constraint_for(qual, tp_name: str):
    """The TypeConstraint a qualifier states for `tp_name`, or None."""
    for tc in getattr(qual, "constraints", None) or []:
        if getattr(tc, "type_param", None) == tp_name:
            return tc
    return None


def _primitiveish(atom: str, groups=None) -> bool:
    """A primitive TYPE NAME, or a GROUP all of whose members are primitives."""
    if primitives.get(atom) is not None:
        return True
    members = (groups or {}).get(atom)
    if not members:
        return False
    return all(primitives.get(m) is not None for m in members)


def _covered(have: frozenset, need: frozenset, groups=None) -> bool:
    """Is every atom of the callee alternative `need` satisfied by the caller
    alternative `have`?

    Two facts the language owns and a bare name comparison cannot see:

    GROUP NESTING. `GROUP HashKey { WordKey, decimal128, Floating }` means
    `K IS WordKey` genuinely satisfies a `HashKey` slot — comparing strings
    reported `FastIntHasher` as under-constrained and ordered correct code to
    add `Hashable`, which a group of integers cannot implement.

    META CATEGORIES. `PRIMITIVE` is satisfied by a caller that constrains to
    primitive type names or a primitive group (`K IS int32, int64` into
    `Dictionary`'s `PRIMITIVE` alternative — IntKeyedDictionary exactly).
    `CLASS` / `BLITTABLE` are decided by the language rather than granted by a
    qualifier, so a forwarder is never asked to restate them.
    """
    for atom in need:
        if atom == "PRIMITIVE":
            if have and all(_primitiveish(x, groups) for x in have):
                continue
            return False
        if atom in _META_ATOMS:
            continue
        if atom in have:
            continue
        members = (groups or {}).get(atom)
        if members and (have & members):
            continue
        return False
    return True


def _satisfies(caller_tc, callee_tc, groups=None) -> frozenset:
    """Atoms the CALLER is missing, or empty when the caller's constraint implies
    the callee's.

    IMPLICATION OVER AN OR-OF-ANDS. A constraint is a list of ALTERNATIVES, each
    a conjunction. The caller implies the callee when EVERY alternative the
    caller admits satisfies at least ONE alternative the callee accepts — i.e.
    for each caller alternative A there is a callee alternative B with B ⊆ A.
    An unconstrained caller (no alternatives) admits everything and so implies
    nothing; an unconstrained callee demands nothing and is always satisfied.

    Returns the shortfall of the FIRST caller alternative that fails, so the
    report can name the specific contracts that are missing.
    """
    callee_alts = [_alt_atom_names(b) for b in (getattr(callee_tc, "alternatives", None) or [])]
    if not callee_alts or all(not b for b in callee_alts):
        return frozenset()  # the slot demands nothing
    caller_alts = (
        [_alt_atom_names(a) for a in (getattr(caller_tc, "alternatives", None) or [])]
        if caller_tc
        else []
    )
    if not caller_alts:
        caller_alts = [frozenset()]  # unconstrained admits everything
    for a in caller_alts:
        # A META-CATEGORY ALTERNATIVE IS NOT COMPARED. `PRIMITIVE` / `BLITTABLE`
        # / `CLASS` are claims about a type's KIND, not a list of contracts it
        # implements, and set-comparing them against interface names is a
        # category error: a primitive satisfies Cloneable / Hashable /
        # Equatable / Comparable intrinsically — that is precisely what
        # `WHEN K IMPLEMENTS Comparable[K]` resolves statically for them — while
        # naming none of those atoms.
        #
        # Measured, not assumed: without this the rule fired on
        # `RedBlackTreeDictionary`, whose `K IS (…4 interfaces…), PRIMITIVE(…)`
        # forwards into `RBNode`'s interface-only `K`. That code is correct and
        # ships.
        #
        # Deliberately NOT a list of "contracts a primitive satisfies" — such a
        # list would be one more hand-written mirror of a fact the language owns,
        # and this session has spent its day removing those. Declining to judge
        # is honest; the interface-only alternatives still carry the check, which
        # is the case this rule was built for.
        if a and a <= _META_ATOMS:
            continue
        # META atoms come off the CALLEE'S REQUIREMENT as well (2026-09-17).
        # `Hasher`'s `K IS (CLASS AND Hashable)` was read as obliging every
        # forwarder to RESTATE `CLASS` in its own qualifier — so
        # `ChainedHashDictionary`, whose K is four interfaces, was told to "add
        # CLASS". A type argument reaching an interface-bearing slot is a class
        # by construction; CLASS/PRIMITIVE/BLITTABLE are categories the language
        # decides, not contracts a qualifier can grant. Same reasoning as the
        # meta-only caller alternative just above, applied to the other side.
        # The RAW alternatives — `_covered` reads the meta atoms rather than
        # stripping them. Stripping turned `{PRIMITIVE}` into `{}`, and the empty
        # set is a subset of everything, so the rule silently went inert.
        _callee_contracts = list(callee_alts)
        if any(_covered(a, b, groups) for b in _callee_contracts):
            continue
        # Report against the CLOSEST callee alternative — the one needing the
        # fewest additions — so the remedy is the smallest true one.
        _gaps = [b - a for b in _callee_contracts if b - a]
        if not _gaps:
            continue
        return min(_gaps, key=len)
    return frozenset()


def check_forwarded_argument_constraints(program: "Program", ctx) -> None:
    """E2146 — a type parameter forwarded into another parametric type must be
    constrained at least as tightly as the receiving slot.

    Checked at the FIELD declaration, which is where the class states that it
    HOLDS the other type. That is the earliest point the obligation exists, and
    it is the point a reader can act on: `Set`'s own qualifier is what has to
    change, not the use site that eventually instantiates it.
    """
    global _program
    _program = program
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    src = getattr(program, "source_file", "") or ""
    classes = getattr(symbols, "classes", None) or {}
    interfaces = getattr(symbols, "interfaces", None) or {}
    group_members = group_member_map(symbols)
    for c in getattr(program, "classes", None) or []:
        _check_forwarded_slots(c, classes, interfaces, group_members, src)


def group_member_map(symbols) -> dict:
    """GROUP name -> every member, transitively, in its written spelling: the map
    `_satisfies` reads to decide whether one constraint implies another."""
    # GROUP membership, expanded TRANSITIVELY: `HashKey { WordKey, decimal128 }`
    # must report every WordKey member too, or `K IS int32` would not be seen to
    # satisfy a `HashKey` slot even though `K IS WordKey` does.
    _raw_groups = getattr(symbols, "groups", None) or {}

    def _members(name, seen=None, namespace=None):
        """Every member of the GROUP `name` (in module `namespace` when it was
        reached qualified), transitively, each in its written spelling."""
        seen = seen or set()
        if (name, namespace) in seen:
            return frozenset()
        seen.add((name, namespace))
        # A qualified member is that module's GROUP (Phase 8 of 11, step 6b); the
        # joined `mod::X` spelling is no table key.
        if namespace and hasattr(_raw_groups, "declared_by"):
            g = _raw_groups.declared_by(name, namespace)
        else:
            g = _raw_groups.get(name)
        out = set()
        if g is not None:
            for index, member in enumerate(g.members):
                member_namespace = g.member_namespace(index)
                spelled = g.qualified_members[index]  # as written, for comparison
                out.add(str(getattr(spelled, "name", "") or spelled))
                out |= _members(str(getattr(member, "name", "") or member), seen, member_namespace)
        return frozenset(out)

    return {str(n): _members(str(n)) for n in _raw_groups}


def _check_forwarded_slots(c, classes, interfaces, group_members, src) -> None:
    """E2146 on one class's field and IMPLEMENTS slots (see the caller)."""
    own_tps = list(getattr(c, "type_params", None) or [])
    qual = getattr(c, "qualifier", None)
    if not own_tps or qual is None:
        return
    # The obligation arises wherever the class NAMES another parametric type
    # with one of its OWN type parameters in a slot. There are TWO such
    # places, and only the first was walked:
    #   • a FIELD           — the class HOLDS the other type
    #   • an IMPLEMENTS ref — the class IS the other type   (2026-09-17)
    #
    # Missing the second let the six kernel dictionaries declare
    # `V IS Cloneable` while implementing `Dictionary[K, V, H]`, whose V slot
    # requires `(Cloneable AND Equatable[V])`. CREATE resolves against the
    # CLASS, so a Cloneable-but-not-Equatable value type passed the looser
    # class qualifier and the violation surfaced as a CLANG error inside the
    # generated `equals` ("invalid operands to binary expression") rather
    # than as a diagnostic at the declaration. Two smokes and a battery case
    # hit it independently before it was traced here.
    _slots = []
    for f in getattr(c, "fields", None) or []:
        ft = getattr(f, "type", None)
        if ft is None:
            continue
        _slots.append(
            (
                getattr(ft, "name", None),
                [str(getattr(a, "name", "") or "") for a in (getattr(ft, "params", None) or [])],
                ft,
            )
        )
    for _impl in class_interface_refs(c):
        # Each IMPLEMENTS edge's arguments, read from its ref's `params` —
        # never parsed out of the fused `Dictionary<K, V, H>` text, whose
        # bracket spelling once left this check silently inert. An argument
        # is a NAME, as on the field path above.
        if _impl.params:
            _slots.append(
                (
                    qualified_edge_name(_impl),
                    [str(getattr(a, "name", "") or "") for a in _impl.params],
                    _impl,
                )
            )
    for fname, args, written in _slots:
        if not fname or not args:
            continue
        _bare = template_names.declaration_key(str(fname))  # M1: an instance stays whole
        # An IMPLEMENTS target is an INTERFACE, so both tables are consulted.
        target = classes.get(_bare) or interfaces.get(_bare)
        if target is None:
            continue
        t_name = str(getattr(target, "name", "") or "")
        t_qual = getattr(target, "qualifier", None)
        t_tps = [str(x) for x in (getattr(target, "type_params", None) or [])]
        if t_qual is None or not t_tps or not t_name:
            continue
        # The positive branch (Phase 9 of 11, step 4): every argument is one of
        # the class's own type variables, and its constraint implies the slot's.
        judged = len(args) == len(t_tps) and all(a in own_tps for a in args)
        for i, arg in enumerate(args):
            # `args` is a list of NAME STRINGS on both paths now (the field
            # path extracts `.name`, which may be "" and is skipped below
            # exactly as before; the IMPLEMENTS path reads each argument
            # ref's `.name` the same way).
            a_name = str(arg or "")
            if not a_name or a_name not in own_tps or i >= len(t_tps):
                continue
            _caller_tc = _constraint_for(qual, a_name)
            _callee_tc = _constraint_for(t_qual, t_tps[i])
            missing = _satisfies(_caller_tc, _callee_tc, group_members)
            if missing:
                judged = False
                # Anchor on the CALLER'S CONSTRAINT, not the qualifier: the
                # `Qualifier` node carries a line but no column, so `at=`
                # on it renders a bare point with no caret. The constraint
                # is also the thing the remedy edits.
                # Anchor on the constraint's FIRST ATOM. `TypeConstraint`
                # carries a line but its col is 0, so a caret cannot be
                # drawn from it; `ConstraintAtom` is positioned (which is
                # why E2111/E2112 render one). The atom is also the right
                # subject — the remedy adds contracts beside it.
                _anchor = qual
                if _caller_tc is not None:
                    _anchor = _caller_tc
                    for _alt in getattr(_caller_tc, "alternatives", None) or []:
                        _ats = getattr(_alt, "atoms", None) or []
                        if _ats:
                            _anchor = _ats[0]
                            break
                # THE FILE COMES OFF THE NODE. `program.source_file` is the
                # PROGRAM's, which is empty on a multi-file module — every
                # class carries its own — so passing it rendered `at :5:0`
                # with no path, and the frame could not be drawn at all
                # (the renderer needs the file to read the source line).
                # Same trap E6051 carried until this morning.
                _src = (
                    ces.file_of(_anchor)
                    or getattr(qual, "source_file", "")
                    or getattr(c, "source_file", "")
                    or src
                )
                _report(
                    2146,
                    _src,
                    getattr(_anchor, "line", 0) or getattr(c, "line", 0) or 0,
                    f"class {c.name!r} forwards its type parameter {a_name!r} into "
                    f"{t_name!r}'s {t_tps[i]!r} slot, which requires "
                    f"{', '.join(sorted(missing))}",
                    at=_anchor,
                    detail=(
                        f"`{c.name}` constrains `{a_name}` less tightly than "
                        f"`{t_name}` requires of `{t_tps[i]}` — add "
                        f"{', '.join(sorted(missing))} to `{a_name}`'s "
                        f"constraint"
                    ),
                )
        if judged:
            _vouch_satisfied(written)


# ── Definition-site pass ────────────────────────────────────────────────────


def validate_qualifier_definitions(program: "Program", ctx, index=None) -> None:
    """E2110 / E2111 / E2112 / E2113 — validate every templated CLASS
    carries a well-formed qualifier, as does every generic METHOD and every
    templated INTERFACE, wherever it is declared."""
    global _program, _in_kernel
    _program = program
    src = getattr(program, "source_file", "") or ""
    # The build's module, as every other kernel-exempt pass reads it
    # (`ctx.module_name`); the merged Program's own `module_name` is not set to
    # "ENVZN" in a kernel build.
    module_name = getattr(ctx, "module_name", None) or getattr(program, "module_name", None)
    _in_kernel = module_name == "ENVZN"
    symbols = getattr(program, "symbols", None)
    interface_names = symbols.interface_names() if symbols else set()
    class_names = symbols.class_names() if symbols else set()
    group_names = set(symbols.groups.keys()) if symbols else set()

    # Every templated CLASS, generic METHOD and templated INTERFACE in the
    # program, read off the node index: the walk this replaces started from
    # `program.classes` and a `program.namespaces` list the Program does not
    # have (a NAMESPACE is a ClassDecl), so a nested templated class went
    # unchecked (Phase 7 of 11, step 10).
    index = index_for(program, index, src)
    # A generic FOREIGN BIND (the kernel's `ev_arr_at[T]`) carries a qualifier too,
    # and was never judged (found by the census, Phase 9 of 11, step 4). Its shape is
    # checked like any other; whether a bind may omit one is unchanged here.
    for entry in index.nodes_of_kind(("ClassDecl", "MethodDecl", "InterfaceDecl", "ForeignDecl")):
        declaration = entry.node
        if not getattr(declaration, "type_params", None):
            continue  # nothing generic here, nothing to check
        d_src = entry.source_file or src
        line = getattr(declaration, "line", 0) or 0
        # A generic FOREIGN BIND is a generic like any other: Envzn has no
        # unconstrained generic (I.K.ix(f)), so a bind's type parameter declares its
        # constraint too. It used to be skipped here, and the kernel's
        # `ev_arr_take[T]` had lost its qualifier unseen (Phase 9 of 11, step 4).
        if entry.kind == "ForeignDecl" and str(
            getattr(declaration, "resolved_from", "") or ""
        ).startswith("evir:"):
            continue  # a dependency's BIND, rebuilt from its sealed `.evir` without the
            # qualifier; its own build judged it (BINDING_FROM_SEALED_DEPENDENCY)
        if getattr(declaration, "qualifier", None) is None:
            if entry.kind == "ForeignDecl":
                _report(
                    2110,
                    d_src,
                    line,
                    f"generic FOREIGN BIND {declaration.name!r} is missing the required "
                    f"`TEMPLATE: GIVEN ...:` qualifier preamble. Every type parameter "
                    f"must declare an explicit constraint — Envzn has no unconstrained "
                    f"generic.",
                )
            if entry.kind == "MethodDecl":
                _report(
                    2110,
                    d_src,
                    line,
                    f"generic METHOD {declaration.name!r} is missing the required "
                    f"`TEMPLATE: GIVEN ...:` qualifier preamble. Every type "
                    f"parameter must declare an explicit constraint — Envzn has "
                    f"no unconstrained generic.",
                )
            label = "INTERFACE" if entry.kind == "InterfaceDecl" else "CLASS"
            _report(
                2110,
                d_src,
                line,
                f"templated {label} {declaration.name!r} is missing the required "
                f"`TEMPLATE: GIVEN ...:` qualifier preamble. Every "
                f"templated {label} must declare an explicit constraint "
                f"on each of its type parameters.",
            )
        # E2158 — FOREIGN_TYPE is a kernel-only qualifier atom.
        qualifier = getattr(declaration, "qualifier", None)
        if module_name != "ENVZN" and qualifier is not None:
            for constraint in qualifier.constraints:
                for alternative in constraint.alternatives:
                    for atom in alternative.atoms:
                        if atom.name == _FOREIGN_TYPE_ATOM:
                            _report(
                                2158,
                                d_src,
                                atom.line,
                                f"TEMPLATE qualifier on {declaration.name!r} names "
                                f"FOREIGN_TYPE, which only the kernel may write",
                                at=atom,
                                detail=(
                                    "a template over a FOREIGN_TYPE could store a raw "
                                    "C pointer in a field (E3037); store the handle in "
                                    "an `opaque` and wrap it inside UNSAFE"
                                ),
                            )
        _validate_qualifier_shape(
            declaration,
            d_src,
            class_names,
            interface_names,
            group_names,
            symbols,
        )
        # The positive branch (Phase 9 of 11, step 4): a generic class that reaches
        # here carries its qualifier (E2110), and its shape held (E2111-E2113 are
        # fatal), so TEMPLATE_QUALIFIED is proven.
        if entry.kind == "ClassDecl":
            _vouch_definition(declaration, "TEMPLATE_QUALIFIED")


def _validate_qualifier_shape(
    c: "ClassDecl",
    src: str,
    class_names: set,
    interface_names: set,
    group_names: set,
    symbols,
) -> None:
    """Cross-check the qualifier's atom names + EXCEPT carve-outs against
    the visible symbol universe. Fires E2111/E2112/E2113 on the first
    offence (per-class)."""
    q = c.qualifier
    if q is None:
        # UNREACHABLE. Every caller tests `qualifier is None` and calls
        # `_report` first, and `_report` ALWAYS raises — `report_fatal` raises
        # when CES is live, and there is an unconditional `raise ValueError`
        # behind it. So the visible fall-through below the missing-qualifier
        # report never executes. Stated as an invariant rather than a silent
        # `return`: if it ever does become reachable, skipping validation
        # quietly would be the worse failure. (Same convention as
        # `parse_assign`'s unreachable operator check.)
        #
        # The RAISE MESSAGE DELIBERATELY NAMES NO E-CODE. `run_diagnostic_protocol.sh`
        # CHECK D is a hard zero on "a raise that names a code it never
        # reports", and it is right to be: a developer who sees an E-code in a
        # message will look it up, and this site reports nothing. The code is
        # named in the COMMENT above (E2110), where it documents the caller
        # without appearing in user-facing text. This is a compiler-internal
        # invariant failure, not a diagnostic.
        raise ces.CompilerInvariantError(
            f"_validate_qualifier_shape reached with no qualifier on "
            f"{getattr(c, 'name', '?')!r}; every caller reports the "
            f"missing-qualifier diagnostic first, and that report raises"
        )
    # type_params on the qualifier must match the class header. Mismatches
    # are surface bugs in the source; surface as E2111 with a precise
    # message rather than its own code.
    if list(q.type_params) != list(c.type_params):
        _report(
            2111,
            src,
            q.line,
            f"TEMPLATE qualifier type parameters {q.type_params!r} do not "
            f"match the class header parameters {c.type_params!r} for "
            f"class {c.name!r}",
            # SPANS (2026-09-16). Both E2111 sites reported at `file:line:0` with
            # no `at=`, so the reader got a bare point and no caret on a
            # diagnostic whose whole subject is one name in a qualifier that may
            # run several lines and carry a dozen atoms.
            at=q,
            detail=(
                f"the qualifier declares {', '.join(q.type_params) or '(none)'}; "
                f"`{c.name}` declares "
                f"{', '.join(c.type_params) or '(none)'} — they must match"
            ),
        )

    else:
        # The positive branch (Phase 9 of 11, step 4): the parameters match.
        _vouch_definition(q, "PARAMS_MATCH_CLASS")

    for tc in q.constraints:
        resolved = True
        for alt in tc.alternatives:
            for atom in alt.atoms:
                resolved = (
                    _validate_atom(
                        c,
                        src,
                        atom,
                        class_names,
                        interface_names,
                        group_names,
                        symbols,
                    )
                    and resolved
                )
        if resolved:
            # Every atom resolved, and every EXCEPT follows a GROUP / PRIMITIVE /
            # BLITTABLE and names its members (no E2111 / E2112 / E2113).
            _vouch_definition(tc, "CONSTRAINT_RESOLVES")


def _validate_atom(
    c: "ClassDecl",
    src: str,
    atom: "ConstraintAtom",
    class_names: set,
    interface_names: set,
    group_names: set,
    symbols,
) -> bool:
    """Resolve the atom's name and validate any EXCEPT carve-out. True when the
    atom resolved and its EXCEPT (if any) is legal."""
    ok = True
    name = atom.name
    is_primitive_atom = name == _PRIMITIVE_ATOM
    is_class_atom = name == _CLASS_ATOM
    is_blittable_atom = name == _BLITTABLE_ATOM
    is_foreign_type_atom = name == _FOREIGN_TYPE_ATOM
    is_array_atom = name == _ARRAY_ATOM
    is_group = name in group_names
    is_interface = name in interface_names
    is_class = name in class_names
    # The other half of the same rule — see `_type_satisfies_atom`. Without it
    # `HASH IS int32, int64` was rejected here as an unresolvable name (E2111)
    # before satisfaction ever ran.
    is_primitive_name = primitives.is_primitive(name)

    if not (
        is_primitive_atom
        or is_class_atom
        or is_blittable_atom
        or is_array_atom
        or is_foreign_type_atom
        or is_group
        or is_interface
        or is_class
        or is_primitive_name
    ):
        ok = False
        _report(
            2111,
            src,
            atom.line,
            f"TEMPLATE qualifier for class {c.name!r} names {name!r} "
            f"which does not resolve to a class, interface, group, or a "
            f"built-in meta-category (PRIMITIVE / CLASS / BLITTABLE / FOREIGN_TYPE / ARRAY)",
            at=atom,
            detail=(
                f"`{name}` resolves to no class, interface or group in scope, "
                f"and is not one of the meta-categories PRIMITIVE / CLASS / "
                f"BLITTABLE / FOREIGN_TYPE / ARRAY"
            ),
        )

    # E6092 — a parametric interface atom must carry its arguments. The atom
    # grammar gained the `[...]`/`OF` tail on 2026-09-15; before that this
    # position could not express the parametric form at all, which is why the
    # bare spelling accumulated here and nowhere else.
    if (
        is_primitive_atom
        or is_class_atom
        or is_blittable_atom
        or is_array_atom
        or is_group
        or is_interface
        or is_class
        or is_primitive_name
        or (is_foreign_type_atom and _in_kernel)
    ):
        # The positive branch (Phase 9 of 11, step 4): the atom resolves (E2111). The
        # kernel-only FOREIGN_TYPE category resolves in the kernel; elsewhere E2158 /
        # E3037 refuse it, so it stays owed there.
        _vouch_atom(atom)

    if is_interface and not atom.type_args:
        iface = (
            symbols.interfaces.get(name)
            if symbols is not None and getattr(symbols, "interfaces", None)
            else None
        )
        _tp = list(getattr(iface, "type_params", None) or [])
        if _tp:
            _report(
                6092,
                src,
                atom.line,
                f"TEMPLATE qualifier for class {c.name!r} names interface "
                f"{name!r} bare, but it declares {len(_tp)} type parameter(s) "
                f"({', '.join(_tp)}) — write `{name}[{', '.join(_tp)}]`",
                at=atom,
                detail=f"interface {name!r} declares {len(_tp)} type "
                f"parameter(s) ({', '.join(_tp)}); name it as "
                f"`{name}[{', '.join(_tp)}]` here, as it is named "
                f"everywhere else",
            )

    if atom.except_members:
        # EXCEPT narrows a category that enumerates (GROUP / PRIMITIVE) or is
        # a computed closure (BLITTABLE). CLASS ("any class") has no closed
        # member list, so EXCEPT is not meaningful there.
        if not (is_primitive_atom or is_group or is_blittable_atom):
            ok = False
            _report(
                2112,
                src,
                atom.line,
                f"TEMPLATE qualifier for class {c.name!r} uses EXCEPT on "
                f"{name!r} — EXCEPT is only legal after a GROUP name, the "
                f"`PRIMITIVE` meta-category, or `BLITTABLE`",
                # Spans, like its E2111 siblings above — reported at col 0 with no
                # caret, on a diagnostic whose subject is ONE atom in a qualifier
                # that may carry a dozen.
                at=atom,
                detail=(
                    f"`{name}` has no member list to subtract from; EXCEPT "
                    f"follows a GROUP, `PRIMITIVE`, or `BLITTABLE`"
                ),
            )
        if is_primitive_atom or is_blittable_atom:
            # Realistic carve-outs (e.g. `boolean`) are primitives; a
            # non-primitive member can't be excluded from these here.
            for m in atom.except_members:
                if not primitives.is_primitive(m):
                    ok = False
                    _report(
                        2113,
                        src,
                        atom.line,
                        f"TEMPLATE qualifier for class {c.name!r}: "
                        f"EXCEPT {m!r} is not a known primitive type",
                    )
        else:  # is_group
            # TRANSITIVE (#14): `Collectable EXCEPT String` is legal even though
            # String is a member of Text, not of Collectable directly. Reading
            # the written list here while the use site reads the closure would
            # reject at the declaration what it then honours at the use site.
            members = set(group_members(symbols, name))
            for m in atom.except_members:
                if m not in members:
                    ok = False
                    _report(
                        2113,
                        src,
                        atom.line,
                        f"TEMPLATE qualifier for class {c.name!r}: "
                        f"EXCEPT {m!r} is not a member of GROUP {name!r}",
                    )
    return ok


# ── Instantiation-site pass ─────────────────────────────────────────────────


def validate_qualifier_instantiations(program: "Program", ctx, index=None) -> None:
    """E2114 — every `Foo[X]` TypeRef where Foo is a templated CLASS with
    a qualifier must have X (and every other type-arg in order) satisfy
    the constraint. Walks every TypeRef in the program: fields, INIT and
    method param / return types, locals. Runs for EVERY module regardless of
    `language_version` (Bug #128) — a bad collection-element type (e.g. a
    `STRUCT` in `Array[…]`) is a defect under 1.x and 2.0 alike; gating it to
    2.0 let the failure degrade to an opaque clang E9028."""
    global _program
    _program = program
    src = getattr(program, "source_file", "") or ""
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    # Build the "templated class with qualifier" lookup table once. Walks both
    # the local program and (already-merged) dep classes through
    # symbols.classes. Dep classes now carry their qualifier too (Bug #128 —
    # `write_headers_file` persists the `TEMPLATE: GIVEN …:` preamble and
    # `parse_headers_file` round-trips it), so kernel collections
    # (Array/Set/Dictionary/…) are enforced at the consuming instantiation site.
    qualified_templates: dict = {}
    for cls_name, cls in symbols.classes.items():
        if getattr(cls, "qualifier", None) is not None:
            qualified_templates[cls_name] = cls
    # A templated INTERFACE carries a qualifier too (`Dictionary[K, V, H]`:
    # `V IS (Cloneable AND Equatable[V]), PRIMITIVE (EXCEPT boolean)`), and a
    # declared `Dictionary[int32, Widget, …]` must honour it. Only classes were
    # collected here (#342), so a holder typed by the interface was never checked.
    for if_name, iface in (getattr(symbols, "interfaces", None) or {}).items():
        if getattr(iface, "qualifier", None) is not None:
            qualified_templates.setdefault(if_name, iface)

    # `opaque[T]` is checked like any template use (I.D.v): its qualifier lives
    # here because the kernel's `opaque` declaration is never published.
    qualified_templates.setdefault("opaque", OPAQUE_TEMPLATE)

    # Every declaration-position TypeRef and every CREATE, wherever it sits:
    # fields, signatures (interface methods and CONVERSIONS operators
    # included), locals in any block — RECOVER arms, MATCH and WHEN arms,
    # lambda bodies, CLEANUP — and multi-assign slots. The walker this
    # replaces started from `program.classes` and followed seven named
    # statement fields, so CLEANUP, operators, interface signatures, RECOVER
    # arms, lambda locals and a MATCH's NONE body were never checked (Phase 7
    # of 11, step 10). The names a node's enclosing CLASS / INTERFACE / generic
    # METHOD bind are type variables there, not concrete types: `Array[T]`
    # inside Array's own body carries T's constraint forward.
    index = index_for(program, index, src)
    for entry, declared, line in declared_type_slots(index):
        _walk_typeref(
            declared,
            line,
            entry.source_file or src,
            _slot_context(entry),
            qualified_templates,
            symbols,
            type_params_in_scope(entry),
            _scope_constraints(entry),
        )
    for entry in index.nodes_of_kind("CreateExpr", not_within=("ForeignDecl",)):
        create = entry.node
        if not getattr(create, "type_args", None):
            continue
        # A CREATE writes the instantiation as a class name plus type
        # arguments; for a HIDDEN class (every kernel Dictionary impl) it is the
        # ONLY place they are written — the holder is typed by the interface (#342).
        instantiated = TypeRef(
            name=create.qualified_class_name,
            params=list(create.type_args),
            line=getattr(create, "line", 0),
        )
        _walk_typeref(
            instantiated,
            getattr(create, "line", 0),
            entry.source_file or src,
            f"CREATE {create.qualified_class_name}[...] in {_place(entry)}",
            qualified_templates,
            symbols,
            type_params_in_scope(entry),
            _scope_constraints(entry),
        )
    # An `IMPLEMENTS` / `EXTENDS` edge is a use site too: `CLASS W IMPLEMENTS
    # Ranked[int32]` asks Ranked's qualifier about int32 exactly as a field
    # typed `Ranked[int32]` does. No pass looked at an edge's arguments, so the
    # kernel's `Equatable OF Dictionary[K, V, H]` was never checked, and the
    # monomorphizer's qualifier skip (§6.0.8 #3) refused it silently (2026-10-14).
    for decl in list(program.classes or ()) + list(getattr(program, "interfaces", None) or ()):
        if isinstance(decl, ast.ClassDecl):
            edges = list(decl.implements_refs or ())
            if isinstance(decl.extends_ref, ast.TypeRef):
                edges.append(decl.extends_ref)
        else:
            edges = list(decl.extends_refs or ())
        bound = frozenset(
            p if isinstance(p, str) else getattr(p, "name", str(p))
            for p in (getattr(decl, "type_params", None) or ())
        )
        # The class's own qualifier states what each of its type variables admits,
        # so an edge forwarding one (`EXTENDS LinkedList[T]`) is judged, not skipped
        # (Phase 9 of 11, step 4). It only lets the walk vouch: a forwarded variable
        # is never refused here.
        qualifier = getattr(decl, "qualifier", None)
        scope = {name: _constraint_for(qualifier, name) for name in bound} if qualifier else {}
        scope = {k: v for k, v in scope.items() if v is not None}
        for edge in edges:
            line = getattr(edge, "line", 0) or getattr(decl, "line", 0)
            _walk_typeref(
                edge,
                line,
                getattr(decl, "source_file", "") or src,
                f"the edges of {decl.name}",
                qualified_templates,
                symbols,
                bound,
                scope,
            )
    # `opaque[T]->wrap` / `->unwrap`: the call-site type argument is the
    # instantiation. Wrapping a T that is neither Cloneable nor a primitive
    # used to reach clang (a deleted copy of `_ev_unique<T>` in the cloner).
    for entry in index.nodes_of_kind("OpaqueReceiver", not_within=("ForeignDecl",)):
        type_arg = getattr(entry.node, "type_arg", None)
        if type_arg is None:
            continue
        line = getattr(entry.node, "line", 0) or getattr(type_arg, "line", 0)
        if getattr(type_arg, "fixed_dims", None) or (
            getattr(type_arg, "is_ndarray", False) and getattr(type_arg, "nd_dims", None)
        ):
            # Its extents are part of its type and inline in its storage, and an
            # opaque holds one shape of array: the runtime-shape one.
            if ces._ces:
                from compiler.common.ces import RecoverableError

                try:
                    ces._ces.report_error(
                        2171,
                        entry.source_file or src,
                        line,
                        getattr(type_arg, "col", 0) or getattr(entry.node, "col", 0) or 0,
                        detail="fixed-size arrays cannot be loaded into an opaque; convert "
                        "it to a runtime-shape array (`INTO T[]`) and wrap that",
                        at=type_arg if getattr(type_arg, "line", 0) else entry.node,
                    )
                except RecoverableError:
                    pass
            continue
        _walk_typeref(
            TypeRef(name="opaque", params=[type_arg], line=line),
            line,
            entry.source_file or src,
            f"opaque[...] in {_place(entry)}",
            qualified_templates,
            symbols,
            type_params_in_scope(entry),
        )


class _OpaqueTemplate:
    """The `opaque` primitive's two statics, as a qualified template."""

    name = "opaque"

    def __init__(self, qualifier: Qualifier):
        self.qualifier = qualifier


# `TEMPLATE: GIVEN TYPE T IS Cloneable, PRIMITIVE (EXCEPT opaque), FOREIGN_TYPE, ARRAY:` — the
# qualifier `kernel/src/opaque.ev` writes above `wrap` and `unwrap`. `wrap`
# captures the cloner a later `clone()` uses, so T must be Cloneable or a
# primitive that copies by value. A FOREIGN_TYPE handle is admitted so a typed
# C pointer can be boxed explicitly (I.D.v (c)); its clone is a shallow pointer
# copy, and E3050 confines the form to UNSAFE. An array is admitted by name (gh
# #587: it satisfies only the ARRAY atom) and held by OpaqueArrayCell. Written twice because consumers never see
# that declaration; `tests/test_opaque_qualifier.py` fails when they differ.
OPAQUE_TEMPLATE = _OpaqueTemplate(
    Qualifier(
        type_params=["T"],
        constraints=[
            TypeConstraint(
                type_param="T",
                alternatives=[
                    ConstraintConjunction(atoms=[ConstraintAtom(name="Cloneable")]),
                    ConstraintConjunction(
                        atoms=[ConstraintAtom(name="PRIMITIVE", except_members=["opaque"])]
                    ),
                    ConstraintConjunction(atoms=[ConstraintAtom(name="FOREIGN_TYPE")]),
                    ConstraintConjunction(atoms=[ConstraintAtom(name="ARRAY")]),
                ],
            ),
        ],
    )
)


def _place(entry) -> str:
    """Where a slot sits, for the message: `class C`, or `C.member` inside one."""
    holder = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("ClassDecl", "InterfaceDecl", "StructDecl", "ConversionsDecl")
        ),
        None,
    )
    holder_name = getattr(holder, "name", "?")
    member = entry.node if entry.kind in _MEMBER_KINDS else None
    if member is None and type(entry.parent).__name__ in _MEMBER_KINDS:
        member = entry.parent
    if member is None:
        member = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ in _MEMBER_KINDS),
            None,
        )
    if member is None:
        return f"class {holder_name}"
    kind = type(member).__name__
    if kind == "InitDecl":
        return f"{holder_name}.INIT"
    if kind == "ConversionOp":
        return f"{holder_name}.OPERATOR {getattr(member, 'kind', '')}".rstrip()
    return f"{holder_name}.{getattr(member, 'name', '?')}"


_MEMBER_KINDS = frozenset({"MethodDecl", "InitDecl", "MethodSig", "ConversionOp"})


def _slot_context(entry) -> str:
    """The message's name for one declaration slot — the spellings the
    class-by-class walker used, so a reader sees the same words."""
    node = entry.node
    name = getattr(node, "name", "?")
    if entry.kind == "FieldDecl":
        return f"field '.{name}' in {_place(entry)}"
    if entry.kind == "Param":
        if entry.field_name == "extra_returns":
            return f"return slot '{name}' of {_place(entry)}"
        return f"param '{name}' of {_place(entry)}"
    if entry.kind in ("VarDecl", "MultiAssignStmt"):
        return f"local '{name}' in {_place(entry)}"
    return f"return type of {_place(entry)}"


# DEAD-CANDIDATE 2026-10-07 — replaced by the node-index walk in
# validate_qualifier_instantiations (Phase 7 of 11, step 10): these followed
# seven named statement fields from program.classes and missed CLEANUP,
# operators, interface signatures, RECOVER arms and lambda locals. Remove
# after a clean full-suite run.
#     def _walk_method_signature(
#         m, class_name: str, method_label: str, src: str,
#         qualified_templates: dict, symbols, bound: frozenset,
#     ) -> None:
#         for p in (getattr(m, "params", []) or []):
#             _walk_typeref(
#                 p.type,
#                 getattr(p, "line", 0) or getattr(m, "line", 0),
#                 src, f"param '{p.name}' of {class_name}.{method_label}",
#                 qualified_templates, symbols, bound,
#             )
#         rt = getattr(m, "return_type", None)
#         if rt is not None:
#             _walk_typeref(
#                 rt, getattr(m, "line", 0), src,
#                 f"return type of {class_name}.{method_label}",
#                 qualified_templates, symbols, bound,
#             )
#         for er in (getattr(m, "extra_returns", []) or []):
#             _walk_typeref(
#                 er.type, getattr(m, "line", 0), src,
#                 f"return slot '{er.name}' of {class_name}.{method_label}",
#                 qualified_templates, symbols, bound,
#             )
#
#
#     def _walk_method_body(
#         stmts, class_name: str, src: str,
#         qualified_templates: dict, symbols, bound: frozenset,
#     ) -> None:
#         if not stmts:
#             return
#         for s in stmts:
#             _walk_stmt(s, class_name, src, qualified_templates, symbols, bound)
#
#
#     def _walk_creates(
#         stmts, class_name: str, src: str,
#         qualified_templates: dict, symbols, bound: frozenset,
#     ) -> None:
#         """`CREATE Foo[X]()` is an instantiation exactly as `Foo[X] name` is, and for
#         a HIDDEN class (every kernel Dictionary impl) it is the ONLY place the type
#         arguments are written — the holder is typed by the interface. The body walk
#         sees declared types only, so a CREATE's arguments went unchecked and
#         `CREATE ShallowDictionary[int32, Widget, …]()` compiled with a V the
#         qualifier forbids (#342). Called once per method/INIT body: `_creates_in`
#         already reaches every nested block."""
#         for ce in _creates_in(stmts or []):
#             if not getattr(ce, "type_args", None):
#                 continue
#             t = TypeRef(name=ce.class_name, params=list(ce.type_args),
#                         line=getattr(ce, "line", 0))
#             _walk_typeref(
#                 t, getattr(ce, "line", 0), src,
#                 f"CREATE {ce.class_name}[...] in class {class_name}",
#                 qualified_templates, symbols, bound,
#             )
#
#
#     def _creates_in(node):
#         """Every CreateExpr reachable from `node` (a statement list, a statement or
#         an expression), found by reflecting over the AST dataclasses — a CREATE can
#         sit in any expression position (an initializer, an argument, a RETURN), and
#         a per-node-kind walk would silently miss the kinds it does not list."""
#         if isinstance(node, list):
#             for x in node:
#                 yield from _creates_in(x)
#             return
#         if not _dc.is_dataclass(node) or isinstance(node, type) or isinstance(node, TypeRef):
#             return
#         if isinstance(node, CreateExpr):
#             yield node
#         for f in _dc.fields(node):
#             v = getattr(node, f.name, None)
#             if isinstance(v, list) or (_dc.is_dataclass(v) and not isinstance(v, type)):
#                 yield from _creates_in(v)
#
#
#     def _walk_stmt(s, class_name: str, src: str,
#                    qualified_templates: dict, symbols,
#                    bound: frozenset) -> None:
#         if isinstance(s, VarDecl):
#             _walk_typeref(
#                 s.type, getattr(s, "line", 0), src,
#                 f"local '{s.name}' in class {class_name}",
#                 qualified_templates, symbols, bound,
#             )
#         for attr in ("body", "then_body", "else_body", "stmts", "block",
#                      "try_body", "finally_body"):
#             v = getattr(s, attr, None)
#             if isinstance(v, list):
#                 _walk_method_body(v, class_name, src,
#                                   qualified_templates, symbols, bound)
#         if isinstance(s, IfStmt):
#             if s.if_clause is not None:
#                 _walk_method_body(s.if_clause.body or [], class_name, src,
#                                   qualified_templates, symbols, bound)
#             for ec in (s.elif_clauses or []):
#                 _walk_method_body(ec.body or [], class_name, src,
#                                   qualified_templates, symbols, bound)
#             if s.else_body:
#                 _walk_method_body(s.else_body, class_name, src,
#                                   qualified_templates, symbols, bound)
#         if isinstance(s, MatchStmt):
#             for arm in (getattr(s, "when_clauses", None) or []):
#                 body = getattr(arm, "body", None)
#                 if isinstance(body, list):
#                     _walk_method_body(body, class_name, src,
#                                       qualified_templates, symbols, bound)
#
#


# The program under analysis, for the proof a satisfied use site vouches.
_program: "Program | None" = None
# Whether the module under analysis is the kernel, where FOREIGN_TYPE may be named.
_in_kernel = False


def _scope_constraints(entry) -> dict:
    """Each type variable bound at `entry`, mapped to the constraint its innermost
    declaring template's qualifier states for it (absent when it states none)."""
    found: dict = {}
    hosts = list(entry.declaration_chain) + [entry.node]
    for host in reversed(hosts):
        qualifier = getattr(host, "qualifier", None)
        for name in getattr(host, "type_params", None) or ():
            name = name if isinstance(name, str) else getattr(name, "name", "")
            if name and name not in found:
                constraint = _constraint_for(qualifier, name) if qualifier is not None else None
                found[name] = constraint
    return {k: v for k, v in found.items() if v is not None}


def _vouch_definition(node, claim: str) -> None:
    """Vouch a qualifier definition claim, where the node owes it: a qualifier copied
    into a template instance owes none (`obligations.outside_template_instance`)."""
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim):
        return
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(obligations, claim), "template_qualifier")


def _vouch_atom(atom) -> None:
    _vouch_definition(atom, "ATOM_RESOLVES")


def _vouch_satisfied(written) -> None:
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(written):
        return
    from compiler.analyze.acceptance.obligations import TYPE_ARGS_SATISFY_QUALIFIER
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(written).owes(TYPE_ARGS_SATISFY_QUALIFIER.name):
        vouch(_program, written, TYPE_ARGS_SATISFY_QUALIFIER, "template_qualifier")


def _walk_typeref(
    t,
    line: int,
    src: str,
    context: str,
    qualified_templates: dict,
    symbols,
    bound: frozenset,
    scope_constraints: "dict | None" = None,
) -> None:
    """Check one TypeRef + recurse into its params for nested cases.
    `bound` carries the in-scope type-parameter names of the enclosing
    class — references like `Array[T]` inside Array.ev's own body skip
    the satisfaction check, since T is a type variable bound by the
    enclosing template, not a concrete type."""
    if t is None:
        return
    name = getattr(t, "name", "")
    params = getattr(t, "params", None) or []

    # Recurse first so the innermost failure is reported first; matches
    # array_bool_diagnostics' walk order.
    for p in params:
        _walk_typeref(p, line, src, context, qualified_templates, symbols, bound, scope_constraints)

    if name in qualified_templates and params:
        cls = qualified_templates[name]
        q = cls.qualifier
        # Loose arity check — if the call site supplies fewer args than the
        # template declares, downstream type-checking will catch it. We
        # only check the args we received.
        judged = len(params) == len(q.constraints)
        for arg, constraint in zip(params, q.constraints):
            arg_name = getattr(arg, "name", "")
            if arg_name in bound:
                # Type-variable reference (e.g. `Array[T]` inside Array's
                # own methods). The enclosing template's qualifier carries
                # the constraint forward; nothing to check at this site.
                # For the census (Phase 9 of 11, step 4) it is judged all the same
                # when the enclosing template constrains it at least as tightly as
                # the slot it fills — the covering test E2146 applies to a field.
                caller = (scope_constraints or {}).get(arg_name)
                if caller is None or _satisfies(caller, constraint):
                    judged = False
                continue
            if not name_resolves(arg_name, getattr(arg, "namespace", None), symbols):
                # The type-arg resolves to nothing in scope (e.g. a
                # cross-module type whose dependency was never built). That is
                # NOT a qualifier violation — undefined_type_diagnostics owns
                # the authoritative E2103 "type not found" here. Firing E2114
                # too would mis-tell the user the type "violates the qualifier".
                judged = False
                continue
            if not _type_satisfies_constraint(arg, constraint, symbols):
                judged = False
                arg_render = ", ".join(getattr(p, "name", "?") for p in params)
                shape = f"{name}[{arg_render}]"
                why = (
                    f"{shape} — type argument {arg_name!r} does not satisfy "
                    f"the qualifier for template {name!r}: "
                    f"{_render_constraint(constraint)} "
                    f"({context})"
                )
                # #15 spans — point at the ARGUMENT, not at the declaration
                # that contains it. `line` here rides the field / param /
                # local, one level out: on `Array[DataValue] arrayValue` that
                # is the right line by luck, and on a multi-line signature it
                # is a line the offending type-arg does not appear on at all.
                # The arg's own span is narrower AND correct, so take its line
                # with it — passing the outer line beside the arg's column
                # would compose two different positions into one location.
                _report(2114, src, getattr(arg, "line", 0) or line, why, at=arg, detail=why)
        if judged:
            # The positive branch (Phase 9 of 11, step 4): every argument was
            # judged against its constraint, and every one satisfies it.
            _vouch_satisfied(t)


def _render_constraint(tc: "TypeConstraint") -> str:
    """Compact human-readable rendering of a TypeConstraint for error msgs."""
    parts = []
    for alt in tc.alternatives:
        if len(alt.atoms) == 1:
            a = alt.atoms[0]
            if a.except_members:
                parts.append(f"{a.name} (EXCEPT {', '.join(a.except_members)})")
            else:
                parts.append(a.name)
        else:
            parts.append("(" + " AND ".join(a.name for a in alt.atoms) + ")")
    return f"{tc.type_param} IS " + ", ".join(parts)


def _excluded_set(atom: "ConstraintAtom", symbols) -> set[str]:
    """The names an atom's `EXCEPT` list actually removes.

    A group name in the list stands for its MEMBERS, transitively — `Collectable
    EXCEPT Text` removes String / DynamicString / ByteBuffer / DynamicByteBuffer,
    because "everything collectable except text" is what it says. Expanding is
    also what makes retaining structure in the closure worth doing: on the
    include side a group name means its members, so it must mean the same on the
    exclude side, or `EXCEPT` silently excludes nothing.

    A non-group name (the ordinary case — `PRIMITIVE EXCEPT boolean`) stands for
    itself, so this reduces to today's behaviour whenever no group is named.
    """
    out: set[str] = set()
    groups = (getattr(symbols, "groups", None) or {}) if symbols else {}
    for m in atom.except_members:
        out.add(m)  # the written name always goes
        if m in groups:
            out |= group_members(symbols, m)
    return out


def _type_satisfies_constraint(arg: "TypeRef", tc: "TypeConstraint", symbols) -> bool:
    """True if the candidate type satisfies any one of the OR alternatives."""
    for alt in tc.alternatives:
        if all(_type_satisfies_atom(arg, atom, symbols) for atom in alt.atoms):
            return True
    return False


def _type_satisfies_atom(arg: "TypeRef", atom: "ConstraintAtom", symbols) -> bool:
    """True if the candidate type satisfies one constraint atom."""
    arg_name = getattr(arg, "name", "")
    if not arg_name:
        return False
    # The atom's written spelling, for comparing against the fixed atoms; a
    # DEPENDENCY's template asked from a consumer names its home module on the
    # atom (Phase 8 step 4), so its table lookups go by `(name, module)` key
    # (Phase 8 of 11, step 6b — the joined key is retired).
    atom_name = atom.qualified_name
    atom_key = (atom.name, atom.name_namespace) if atom.name_namespace else atom.name

    # An array is judged as an ARRAY, never as its element type (gh #587): `int32[]`
    # is no `int32`, no PRIMITIVE, and not the Cloneable/Equatable/Hashable/Comparable
    # an int32 satisfies intrinsically. It satisfies the ARRAY atom and nothing else.
    shaped = bool(
        getattr(arg, "is_array", False)
        or getattr(arg, "fixed_dims", None)
        or getattr(arg, "is_ndarray", False)
        or getattr(arg, "is_sso", False)
    )
    if atom_name == _ARRAY_ATOM:
        return shaped
    if shaped:
        return False

    if atom_name == _PRIMITIVE_ATOM:
        if not primitives.is_primitive(arg_name):
            return False
        return arg_name not in set(atom.except_members)

    # A CONCRETE PRIMITIVE NAME is an atom in its own right (Brian,
    # 2026-09-15): `HASH IS int32, int64, uint32, uint64` states the positive
    # list directly. Before this, naming the members you DO want was
    # inexpressible — the only way to bound a type parameter to a handful of
    # primitives was `PRIMITIVE (EXCEPT …)`, enumerating everything you DON'T
    # want, which is longer, has to be re-checked whenever a primitive is added,
    # and reads as the opposite of the intent.
    #
    # Matching is by EXACT NAME. Primitives have no subtyping, so there is no
    # widening to consider: `int32` admits `int32`. `EXCEPT` is not legal here
    # and E2112 already says so — a single name enumerates nothing to carve out.
    if primitives.is_primitive(atom_name):
        return arg_name == atom_name

    # Serializable — DERIVE-BY-USE (I.P.a). A type does NOT satisfy this by
    # declaring `IMPLEMENTS Serializable`; the whole point is that it declares
    # nothing. It satisfies it when the compiler CAN synthesize a codec for it —
    # i.e. when the serde closure admits it (every non-DERIVED field serializable).
    # So `GIVEN TYPE T IS Serializable` consults the closure, not the implements
    # list, and the qualifier is what gives `Codec.parse[T]` its teeth.
    # DEAD-CANDIDATE 2026-10-21 explicit AUTO codecs (serde plan Phase 11): `IS Serializable` means IMPLEMENTS Serializable now (design §4.6); remove after a clean full run.
    # if atom_name == "Serializable":
    #     closure = getattr(symbols, "serializable_types", None) or set()
    #     return arg_name in closure

    # CLASS — any reference type: a class, an abstract class or an INTERFACE.
    # Primitives/structs/enums use built-in operators, so they never satisfy
    # CLASS (that's the point: e.g. `Equatable[T] GIVEN T IS CLASS`). An
    # interface does (Brian, 2026-10-14): the kernel's `INTERFACE Dictionary[K,
    # V, H] EXTENDS … Equatable OF Dictionary[K, V, H]` hands Equatable an
    # interface, and reading CLASS as "in symbols.classes" made the §6.0.8 #3
    # qualifier skip refuse that instance with nothing reported.
    if atom_name == _CLASS_ATOM:
        return symbols is not None and (
            arg_name in symbols.classes or arg_name in (getattr(symbols, "interfaces", None) or {})
        )

    # FOREIGN_TYPE — any `FOREIGN_TYPE BIND` handle in scope. Kernel-only to
    # write (E2158); in practice it is `opaque[T]`'s third alternative.
    if atom_name == _FOREIGN_TYPE_ATOM:
        return symbols is not None and arg_name in (
            getattr(symbols, "foreign_type_names", None) or set()
        )

    # BLITTABLE — the computed value-copyable closure, EXCEPT-narrowable.
    if atom_name == _BLITTABLE_ATOM:
        blittable = getattr(symbols, "blittable_types", None) or set()
        if arg_name not in blittable:
            return False
        return arg_name not in set(atom.except_members)

    # Value-semantic interfaces satisfied intrinsically by primitives and
    # (for Cloneable) by STRUCTs. Neither can syntactically IMPLEMENT an
    # interface, but both carry the value semantics these interfaces name —
    # so `Array[Pair]` (Pair a STRUCT, Array's qualifier `Cloneable,
    # PRIMITIVE`) and `Set[int32, …]` (int32 IS `Hashable AND Equatable`)
    # are legal instantiations. Checked ahead of the IMPLEMENTS walk because
    # primitives/structs are absent from `symbols.classes`.
    #
    # `opaque` is the odd one out: it is a *move-only* primitive (deleted
    # C++ copy/assign), so it has no value semantics and satisfies none of
    # these interfaces — it offers an explicit `clone()`, not value copy.
    # Excluding it here makes `Array[opaque]` / `Set[opaque]` /
    # `SortedList[opaque]` fall through to a clean E2114 use-site rejection
    # instead of compiling to clang errors deep in a kernel header.
    if (
        atom_name in _PRIMITIVE_VALUE_INTERFACES
        and primitives.is_primitive(arg_name)
        and not primitives.is_move_only(arg_name)
    ):
        # number/complex are value-class-backed: Equatable (and Cloneable —
        # value-copy) but NOT Hashable and NOT Comparable. A `number` can hold a
        # float at runtime ⇒ no statically-stable hash key and no reliable total
        # order, so it is rejected as a Dictionary/Set key and as an ordered
        # (SortedList / RB-tree) element — while staying fine as a value.
        # decimal128 is the EXCEPTION (DESIGN_QUEUE #40): it is exact and
        # cohort-normalized (1.0/1.00/1 hash + compare equal), so it IS Hashable
        # AND Comparable — a valid Dictionary/Set key and SortedList element.
        if (
            primitives.is_value_class_backed(arg_name)
            and arg_name != "decimal128"
            and atom_name in ("Hashable", "Comparable")
        ):
            return False
        return arg_name not in set(atom.except_members)
    if (
        atom_name in _STRUCT_VALUE_INTERFACES
        and symbols is not None
        and symbols.is_struct(arg_name)
    ):
        return arg_name not in set(atom.except_members)

    # GROUP membership — arg's name is in the GROUP's TRANSITIVE member set
    # (#14). A member may itself be a group, so `String` satisfies `Collectable`
    # via `Text`; the closure retains both, so naming either works.
    if symbols is not None and symbols.is_group(atom_key):
        if arg_name not in group_members(symbols, atom_key):
            return False
        return arg_name not in _excluded_set(atom, symbols)

    # INTERFACE — arg's class declares IMPLEMENTS atom_name (transitively).
    if symbols is not None and symbols.is_interface(atom_key):
        # An interface-typed argument satisfies an interface atom when it IS
        # that interface or transitively EXTENDS it — admits heterogeneous
        # element collections (Array[Cloneable], Array[Sink] where
        # `INTERFACE Sink EXTENDS Cloneable`).
        h = symbols.hierarchy or build_type_hierarchy(symbols)
        if arg_name in symbols.interfaces:
            return h.interface_is_or_extends(arg_name, atom_key)
        # Through an implemented interface's EXTENDS too (gh #497): a class that is
        # Cloneable because its interface EXTENDS Cloneable satisfies `Cloneable`.
        return h.class_reaches_interface(arg_name, atom_key)

    # CLASS (abstract or concrete) — arg equals the class or extends it
    # transitively.
    if symbols is not None and symbols.is_class(atom_key):
        h = symbols.hierarchy or build_type_hierarchy(symbols)
        return h.class_is_or_extends(arg_name, atom_key)

    return False
