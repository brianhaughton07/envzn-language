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
#   Both run on every module; their passes in
#   analyze/pipeline_definition.build_pipeline carry no gate.
#
#   `PRIMITIVE` is a reserved built-in atom meaning "any type for which
#   `primitives.is_primitive(name)` is True" — the kernel's canonical
#   primitive registry. EXCEPT-after-PRIMITIVE narrows that set.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.template_qualifier_diagnostics — V1 Part I analyzer checks for
the `TEMPLATE: GIVEN ...:` qualifier preamble (CONSTITUTION template
qualifier section).

Codes raised:
  E2110  templated CLASS missing required qualifier (definition site)
  E2111  qualifier names unknown type / interface / group (definition site)
  E2112  EXCEPT clause used on non-group constraint atom (definition site)
  E2113  EXCEPT member is not in the named group / PRIMITIVE (definition)
  E2114  template instantiation type-arg violates qualifier (use site)
  E2146  forwarded type parameter looser than its destination slot
  E2158  FOREIGN_TYPE atom outside the kernel
  E6092  parametric interface atom missing its type arguments

Both passes run on every module; no `language_version` gate applies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.common import template_names
from compiler.common.identity_facts import render_typeref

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
#                or an interface its element type would satisfy — a template that
#                holds arrays says so.
_ARRAY_ATOM = "ARRAY"

# Value-semantic interfaces that primitives and STRUCTs satisfy intrinsically
# without an explicit IMPLEMENTS clause: primitives (I.D.i) carry no methods (so
# they can't IMPLEMENT anything) yet have built-in `==` / `<` / hashing and
# are trivially copyable; STRUCTs (I.J.iv) can't IMPLEMENT yet are value-copyable
# (a member-wise / by-value clone). A qualifier atom naming one of these
# interfaces must therefore accept the corresponding value type. Primitives
# cover the comparison/hash/copy quartet; STRUCTs cover only copyability
# (a struct's fields aren't guaranteed equatable/hashable/comparable).
_PRIMITIVE_VALUE_INTERFACES = frozenset({"Hashable", "Equatable", "Comparable", "Cloneable"})
_STRUCT_VALUE_INTERFACES = frozenset({"Cloneable"})


def _report(
    code: int, src: str, line: int, msg: str, *, at=None, detail: str | None = None
) -> None:
    """Does:    reports a fatal template-qualifier diagnostic, then raises so the pass-unit harness
             can pluck out the `E<code>` token regardless.
    When:    every check in this module (E2110-E2114, E2146, E2158, E6092);
             call_type_arg_diagnostics, as `_report_forwarded`.
    Expects: code: the diagnostic number. src, line: its location; the column is 0 unless `at`
             supplies one. msg: the ValueError's text. at: the AST node the diagnostic POINTS AT
             (the spans protocol), or None. detail: the per-site dynamic context printed beneath the
             location, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through the CES engine, fatal, so the build fails. With no engine, a ValueError
             naming the line, the code and `msg`.

    The reporter reads `at`'s range, so the rendered location carries a column and a
    caret instead of the bare `file:line:0` point. Without `detail` the user is shown
    the static catalog prose ALONE, which for E2114 names neither the template,
    nor the offending type argument, nor the constraint it failed. That was the
    live failure: a kernel build reported

        error [E2114] ... at .../DataValue.ev:61:0

    on a line holding `INTERNAL Array[DataValue] arrayValue`, and told the
    reader nothing about which of the two collection fields on that declaration
    was wrong or why.

    Both default to None. THIS FILE IS NOT SPAN-COMPLETE just because CHECK A of
    `run_span_census.sh` stops listing this line: the census counts reporter CALL
    SITES, and this one wrapper serves many codes. E2110 and E2113 still report a
    point; E2111, E2112, E2114, E2146, E2158 and E6092 pass `at`.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0, detail=detail, at=at)
    raise ValueError(f"line {line}: E{code} — {msg}")


# ── E2146  a forwarded type parameter must satisfy its destination slot ──────


# Kind claims, not contract lists — see `_satisfies`.
_META_ATOMS = frozenset({"PRIMITIVE", "BLITTABLE", "CLASS", "FOREIGN_TYPE", "ARRAY"})


def _alt_atom_names(alt) -> frozenset:
    """Does:    collects the BARE atom names of one AND-conjunction.
    When:    _satisfies, for each caller and callee alternative.
    Expects: alt: a ConstraintConjunction.
    Returns: the atoms' declaration keys (a template instance's name stays whole, M1); empty for an
             alternative with no named atom.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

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
    """Does:    finds the TypeConstraint a qualifier states for one type parameter.
    When:    _check_forwarded_slots, validate_qualifier_instantiations and _scope_constraints;
             call_resolutions and call_type_arg_diagnostics.
    Expects: qual: a Qualifier, or None. tp_name: the type parameter's name.
    Returns: the TypeConstraint.
    Mutates: nothing.
    Fails:   returns None when the qualifier is None or states nothing for that parameter.
    Errors:  never.
    """
    for tc in getattr(qual, "constraints", None) or []:
        if getattr(tc, "type_param", None) == tp_name:
            return tc
    return None


def _primitiveish(atom: str, groups=None) -> bool:
    """Does:    tests whether an atom is a primitive TYPE NAME, or a GROUP all of whose members are
             primitives.
    When:    _covered, for a callee's `PRIMITIVE` atom.
    Expects: atom: an atom name. groups: GROUP name -> members (group_member_map), or None.
    Returns: True in those cases; False otherwise, and for a group with no members.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if primitives.get(atom) is not None:
        return True
    members = (groups or {}).get(atom)
    if not members:
        return False
    return all(primitives.get(m) is not None for m in members)


def _covered(have: frozenset, need: frozenset, groups=None) -> bool:
    """Does:    tests whether every atom of a callee alternative is satisfied by a caller
             alternative.
    When:    _satisfies.
    Expects: have: the caller alternative's bare atom names. need: the callee alternative's. groups:
             GROUP name -> transitive members, or None.
    Returns: True when each needed atom is: `PRIMITIVE` covered by a caller made only of primitive
             names or primitive groups; another meta atom (`BLITTABLE`, `CLASS`, `FOREIGN_TYPE`,
             `ARRAY`), always; an atom the caller names; or a GROUP one of whose members the caller
             names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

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
    """Does:    finds the atoms a CALLER constraint is missing to imply a CALLEE constraint.
    When:    _check_forwarded_slots (E2146) and _walk_typeref (the census of forwarded type
             variables); call_type_arg_diagnostics.
    Expects: caller_tc: the caller's TypeConstraint, or None. callee_tc: the slot's TypeConstraint,
             or None. groups: GROUP name -> transitive members, or None.
    Returns: the shortfall of the FIRST caller alternative that fails, against the callee
             alternative needing the fewest additions, so the report can name the specific contracts
             missing; empty when the caller implies the callee or the callee demands nothing. A
             caller alternative made only of meta atoms is not compared (a kind claim is not a
             contract list), and so never fails.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    IMPLICATION OVER AN OR-OF-ANDS. A constraint is a list of ALTERNATIVES, each
    a conjunction. The caller implies the callee when EVERY alternative the
    caller admits satisfies at least ONE alternative the callee accepts — i.e.
    for each caller alternative A there is a callee alternative B with B ⊆ A.
    An unconstrained caller (no alternatives) admits everything and so implies
    nothing; an unconstrained callee demands nothing and is always satisfied.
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
        # META atoms come off the CALLEE'S REQUIREMENT as well.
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
    """Does:    requires a type parameter forwarded into another parametric type to be constrained
             at least as tightly as the receiving slot.
    When:    the analyzer pipeline's forwarded-argument pass (pipeline_definition).
    Expects: program: the analyzed Program, with its symbol tables. ctx: the pipeline context;
             unused.
    Returns: nothing.
    Mutates: sets the module global `_program`, read by the proofs; through _check_forwarded_slots,
             records TYPE_ARGS_SATISFY_QUALIFIER.
    Fails:   does nothing when the program has no symbol tables.
    Errors:  none of its own; E2146 from _check_forwarded_slots propagates.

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
    """Does:    maps every GROUP name to every member, transitively, in its written spelling: the
             map `_satisfies` reads to decide whether one constraint implies another.
    When:    check_forwarded_argument_constraints; call_type_arg_diagnostics.
    Expects: symbols: the symbol tables.
    Returns: group name -> frozenset of member spellings; `HashKey { WordKey, decimal128 }` reports
             every WordKey member too, or `K IS int32` would not be seen to satisfy a `HashKey` slot
             even though `K IS WordKey` does.
    Mutates: nothing.
    Fails:   an unknown member group contributes only its own name.
    Errors:  never.
    """
    # GROUP membership, expanded TRANSITIVELY: `HashKey { WordKey, decimal128 }`
    # must report every WordKey member too, or `K IS int32` would not be seen to
    # satisfy a `HashKey` slot even though `K IS WordKey` does.
    _raw_groups = getattr(symbols, "groups", None) or {}

    def _members(name, seen=None, namespace=None):
        """Does:    collects every member of one GROUP, transitively, each in its written spelling.
        When:    group_member_map, per group; recursively on itself for a member group.
        Expects: name: the group's bare name. seen: the (name, module) pairs already expanded, or
                 None. namespace: the module, when the group was reached qualified (the
                 joined `mod::X` spelling is no table key), or None.
        Returns: the frozenset of member spellings.
        Mutates: seen.
        Fails:   returns an empty set for a group already expanded on this path (a cycle) or one
                 that does not resolve.
        Errors:  never.
        """
        seen = seen or set()
        if (name, namespace) in seen:
            return frozenset()
        seen.add((name, namespace))
        # A qualified member is that module's GROUP; the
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
    """Does:    checks one class's forwarded type parameters (E2146) in both places the class NAMES
             another parametric type with one of its OWN type parameters: a FIELD (the class HOLDS
             the other type) and an IMPLEMENTS ref (the class IS the other type).
    When:    check_forwarded_argument_constraints, once per class.
    Expects: c: the ClassDecl. classes, interfaces: the symbol tables' declarations by name.
             group_members: from group_member_map. src: the fallback source file.
    Returns: nothing.
    Mutates: records TYPE_ARGS_SATISFY_QUALIFIER on a slot whose every argument is one of the
             class's type variables and whose constraints all imply the slot's.
    Fails:   does nothing for a class with no type parameters or no qualifier; skips a slot whose
             target is unknown or has no qualifier.
    Errors:  E2146, fatal, so the build fails (through _report), anchored on the caller constraint's
             first atom and the file that holds it.

    Missing the IMPLEMENTS slot let the six kernel dictionaries declare `V IS Cloneable` while
    implementing `Dictionary[K, V, H]`, whose V slot requires `(Cloneable AND Equatable[V])`, and
    the violation surfaced as a CLANG error inside the generated `equals`.
    """
    own_tps = list(getattr(c, "type_params", None) or [])
    qual = getattr(c, "qualifier", None)
    if not own_tps or qual is None:
        return
    # The obligation arises wherever the class NAMES another parametric type
    # with one of its OWN type parameters in a slot. There are TWO such
    # places, and only the first was walked:
    #   • a FIELD           — the class HOLDS the other type
    #   • an IMPLEMENTS ref — the class IS the other type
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
        # The positive branch: every argument is one of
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
    """Does:    requires every templated CLASS, generic METHOD, templated INTERFACE and generic
             FOREIGN BIND, wherever it is declared, to carry a well-formed qualifier.
    When:    the analyzer pipeline's qualifier-definition pass (pipeline_definition).
    Expects: program: the analyzed Program. ctx: the pipeline context, for its `module_name`. index:
             the shared node index, or None to build one.
    Returns: nothing.
    Mutates: sets the module globals `_program` and `_in_kernel` (the build's module is "ENVZN").
             Records TEMPLATE_QUALIFIED on each generic class that passed, and the shape proofs of
             _validate_qualifier_shape.
    Fails:   skips a declaration with no type parameters, and a dependency's BIND rebuilt from its
             sealed `.evir` without the qualifier (its own build judged it).
    Errors:  E2110 for a missing qualifier (Envzn has no unconstrained generic, I.K.ix(f)); E2158
             for a FOREIGN_TYPE atom outside the kernel; and E2111, E2112, E2113, E6092 from the
             shape checks. Each is fatal, so the build fails (through _report).
    """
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
    # unchecked.
    index = index_for(program, index, src)
    # A generic FOREIGN BIND (the kernel's `ev_arr_at[T]`) carries a qualifier too,
    # and was never judged (found by the census). Its shape is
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
        # `ev_arr_take[T]` had lost its qualifier unseen.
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
        # The positive branch: a generic class that reaches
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
    """Does:    cross-checks a qualifier's type parameters, atom names and EXCEPT carve-outs against
             the declaration and the visible symbol universe.
    When:    validate_qualifier_definitions, per generic declaration.
    Expects: c: the declaration (a class, method, interface or FOREIGN BIND) carrying the qualifier.
             src: the source file. class_names, interface_names, group_names: the visible names.
             symbols: the symbol tables, or None.
    Returns: nothing.
    Mutates: records PARAMS_MATCH_CLASS when the type parameters match, CONSTRAINT_RESOLVES per
             constraint whose atoms all resolved, and ATOM_RESOLVES (through _validate_atom).
    Fails:   never.
    Errors:  E2111 when the qualifier's type parameters differ from the header's, and the atom
             diagnostics of _validate_atom; each fatal, so the build fails at the first offence.
             CompilerInvariantError when the declaration has no qualifier: unreachable, since every
             caller reports E2110 first and that report raises.
    """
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
            # SPANS. Both E2111 sites reported at `file:line:0` with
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
        # The positive branch: the parameters match.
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
    """Does:    resolves one atom's name and validates any EXCEPT carve-out.
    When:    _validate_qualifier_shape, per atom.
    Expects: c: the declaration, for messages. src: the source file. atom: the ConstraintAtom.
             class_names, interface_names, group_names: the visible names. symbols: the symbol
             tables, or None.
    Returns: True when the atom resolved and its EXCEPT (if any) is legal. Since every finding
             raises, a return is True in practice.
    Mutates: records ATOM_RESOLVES on an atom that resolves; FOREIGN_TYPE counts only in the kernel.
    Fails:   never.
    Errors:  E2111 for a name that is no class, interface, group, primitive or meta-category; E6092
             for a parametric interface named bare; E2112 for EXCEPT after anything but a GROUP,
             `PRIMITIVE` or `BLITTABLE`; E2113 for an EXCEPT member that is not a primitive (after
             PRIMITIVE / BLITTABLE) or not in the GROUP's transitive closure. Each is fatal,
             so the build fails.
    """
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
    # grammar has a `[...]`/`OF` tail for exactly this: the parametric form.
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
        # The positive branch: the atom resolves (E2111). The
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
            # TRANSITIVE: `Collectable EXCEPT String` is legal even though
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
    """Does:    requires every use of a qualified template, `Foo[X]`, to have X (and every other
             type argument in order) satisfy the constraint: in every declared type slot, every
             CREATE, every IMPLEMENTS / EXTENDS edge, and every `opaque[T]->wrap` / `->unwrap` call.
    When:    the analyzer pipeline's qualifier-instantiation pass (pipeline_definition), for EVERY
             module regardless of `language_version`: a bad collection-element type (e.g.
             a `STRUCT` in `Array[…]`) is a defect under 1.x and 2.0 alike; gating it to 2.0 let the
             failure degrade to an opaque clang E9028.
    Expects: program: the analyzed Program, with its symbol tables. ctx: the pipeline context;
             unused. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: sets the module global `_program`; records TYPE_ARGS_SATISFY_QUALIFIER where a use was
             judged whole and satisfied.
    Fails:   does nothing when the program has no symbol tables. A name bound as a type variable at
             the use is not judged against the slot.
    Errors:  E2114 (through _walk_typeref), fatal, so the build fails. E2171 for a fixed-size array
             loaded into an opaque, an error reported only with a CES engine, its RecoverableError
             caught.

    The templates are the symbol tables' qualified classes (dependencies' too: their
    `.headers` round-trip the `TEMPLATE: GIVEN …:` preamble), the qualified
    interfaces, and `opaque`, whose qualifier lives here as OPAQUE_TEMPLATE (I.D.v).
    """
    global _program
    _program = program
    src = getattr(program, "source_file", "") or ""
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    # Build the "templated class with qualifier" lookup table once. Walks both
    # the local program and (already-merged) dep classes through
    # symbols.classes. Dep classes carry their qualifier too
    # (`write_headers_file` persists the `TEMPLATE: GIVEN …:` preamble and
    # `parse_headers_file` round-trips it), so kernel collections
    # (Array/Set/Dictionary/…) are enforced at the consuming instantiation site.
    qualified_templates: dict = {}
    for cls_name, cls in symbols.classes.items():
        if getattr(cls, "qualifier", None) is not None:
            qualified_templates[cls_name] = cls
    # A templated INTERFACE carries a qualifier too (`Dictionary[K, V, H]`:
    # `V IS (Cloneable AND Equatable[V]), PRIMITIVE (EXCEPT boolean)`), and a
    # declared `Dictionary[int32, Widget, …]` must honour it. Only classes were
    # collected here, so a holder typed by the interface was never checked.
    for if_name, iface in (getattr(symbols, "interfaces", None) or {}).items():
        if getattr(iface, "qualifier", None) is not None:
            qualified_templates.setdefault(if_name, iface)

    # `opaque[T]` is checked like any template use (I.D.v): its qualifier lives
    # here because the kernel's `opaque` declaration is never published.
    qualified_templates.setdefault("opaque", OPAQUE_TEMPLATE)

    # Every declaration-position TypeRef and every CREATE, wherever it sits:
    # fields, signatures (interface methods and CONVERSIONS operators
    # included), locals in any block — RECOVER arms, MATCH and WHEN arms,
    # lambda bodies, CLEANUP — and multi-assign slots. The walker this replaces
    # started from `program.classes` and followed seven named statement fields,
    # so CLEANUP, operators, interface signatures, RECOVER arms, lambda locals
    # and a MATCH's NONE body were never checked. The names a node's enclosing
    # CLASS / INTERFACE / generic METHOD bind are type variables there, not
    # concrete types: `Array[T]` inside Array's own body carries T's constraint
    # forward.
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
        # ONLY place they are written — the holder is typed by the interface.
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
    # monomorphizer's qualifier skip refused it silently.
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
        # so an edge forwarding one (`EXTENDS LinkedList[T]`) is judged, not skipped. It only lets
        # the walk vouch: a forwarded variable is never refused here.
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
        """Does:    wraps a qualifier as a template the instantiation walk can look up by name.
        When:    once at import, building OPAQUE_TEMPLATE.
        Expects: qualifier: the `opaque` primitive's Qualifier.
        Returns: nothing.
        Mutates: sets self.qualifier.
        Fails:   never.
        Errors:  never.
        """
        self.qualifier = qualifier


# `TEMPLATE: GIVEN TYPE T IS Cloneable, PRIMITIVE (EXCEPT opaque), FOREIGN_TYPE, ARRAY:` — the
# qualifier `kernel/src/opaque.ev` writes above `wrap` and `unwrap`. `wrap`
# captures the cloner a later `clone()` uses, so T must be Cloneable or a
# primitive that copies by value. A FOREIGN_TYPE handle is admitted so a typed
# C pointer can be boxed explicitly (I.D.v (c)); its clone is a shallow pointer
# copy, and E3050 confines the form to UNSAFE. An array is admitted by name (it
# satisfies only the ARRAY atom) and held by OpaqueArrayCell. Written twice because consumers
# never see that declaration; `tests/test_opaque_qualifier.py` fails when they differ.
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
    """Does:    names where a slot sits, for a message: `class C`, or `C.member` inside one.
    When:    _slot_context and validate_qualifier_instantiations.
    Expects: entry: the slot's node-index entry.
    Returns: "class C"; "C.INIT"; "C.OPERATOR <kind>"; or "C.name" for a method or interface
             signature. The holder is the innermost class, interface, struct or CONVERSIONS block;
             "?" when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    names one declaration slot for a message, in the spellings the class-by-class walker
             used, so a reader sees the same words.
    When:    validate_qualifier_instantiations, per declared type slot.
    Expects: entry: the slot's node-index entry.
    Returns: "field '.f' in …", "return slot 'r' of …", "param 'p' of …", "local 'x' in …", or
             "return type of …".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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


# The program under analysis, for the proof a satisfied use site vouches.
_program: "Program | None" = None
# Whether the module under analysis is the kernel, where FOREIGN_TYPE may be named.
_in_kernel = False


def _scope_constraints(entry) -> dict:
    """Does:    maps each type variable bound at a node to the constraint its innermost declaring
             template's qualifier states for it.
    When:    validate_qualifier_instantiations, for declared type slots and CREATEs.
    Expects: entry: the node-index entry.
    Returns: name -> TypeConstraint; a variable whose template states no constraint is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    records a qualifier definition claim on a node, where the node owes it: a qualifier
             copied into a template instance owes none (`obligations.outside_template_instance`).
    When:    validate_qualifier_definitions, _validate_qualifier_shape and _vouch_atom.
    Expects: node: the declaration, qualifier, constraint or atom. claim: an obligation's name.
    Returns: nothing.
    Mutates: the proofs of the module global `_program`.
    Fails:   does nothing when there is no verdict ledger or it does not owe the claim for that
             node.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim):
        return
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, node, getattr(obligations, claim), "template_qualifier")


def _vouch_atom(atom) -> None:
    """Does:    records ATOM_RESOLVES on an atom.
    When:    _validate_atom.
    Expects: atom: the ConstraintAtom.
    Returns: nothing.
    Mutates: the proofs of the module global `_program` (through _vouch_definition).
    Fails:   as _vouch_definition.
    Errors:  never.
    """
    _vouch_definition(atom, "ATOM_RESOLVES")


def _vouch_satisfied(written) -> None:
    """Does:    records TYPE_ARGS_SATISFY_QUALIFIER on a written type use.
    When:    _walk_typeref and _check_forwarded_slots.
    Expects: written: the TypeRef (or edge ref) whose arguments were judged.
    Returns: nothing.
    Mutates: the proofs of the module global `_program`.
    Fails:   does nothing when there is no verdict ledger or it does not owe the claim.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(written):
        return
    from compiler.analyze.acceptance.obligations import TYPE_ARGS_SATISFY_QUALIFIER
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(written).owes(TYPE_ARGS_SATISFY_QUALIFIER.name):
        vouch(_program, written, TYPE_ARGS_SATISFY_QUALIFIER, "template_qualifier")


def _written(t, symbols) -> str:
    """Does:    spells a type argument as the developer wrote it, array suffix and type arguments
             included, module qualifiers dropped (`int32[]`, `Array[Point]`).
    When:    _walk_typeref and call_type_arg_diagnostics, naming the argument E2114 refuses.
    Expects: t: a TypeRef. symbols: the symbol tables.
    Returns: the spelling; the bare name when no spelling can be rendered.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    spelling = render_typeref(t, symbols, qualified=False)[0]
    return spelling or (getattr(t, "name", "") or "?")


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
    """Does:    checks one TypeRef's type arguments against its template's qualifier, after
             recursing into the arguments so the innermost failure is reported first.
    When:    validate_qualifier_instantiations; recursively on itself.
    Expects: t: a TypeRef, or None. line: the enclosing slot's line, used when an argument has none.
             src: the source file. context: the slot's description. qualified_templates: name ->
             qualified class, interface or OPAQUE_TEMPLATE. symbols: the symbol tables. bound: the
             type-parameter names in scope. scope_constraints: each bound name's constraint, or
             None.
    Returns: nothing.
    Mutates: records TYPE_ARGS_SATISFY_QUALIFIER when every argument was judged and satisfied.
    Fails:   does nothing for None or an unqualified template. Only the arguments received are
             checked (a short list is left to type-checking). A bound type variable (`Array[T]`
             inside Array's own body) is not refused: the enclosing qualifier carries its constraint
             forward. An argument that resolves to nothing is E2103's (undefined_type_diagnostics),
             not a qualifier violation.
    Errors:  E2114 at the argument's own span, fatal, so the build fails.
    """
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
                # For the census it is judged all the same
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
                # Each argument as written, its array suffix kept: `int32[]` is not `int32`.
                arg_render = ", ".join(_written(p, symbols) for p in params)
                shape = f"{name}[{arg_render}]"
                why = (
                    f"{shape} — type argument {_written(arg, symbols)!r} does not satisfy "
                    f"the qualifier for template {name!r}: "
                    f"{_render_constraint(constraint)} "
                    f"({context})"
                )
                # Point at the ARGUMENT, not at the declaration
                # that contains it. `line` here rides the field / param /
                # local, one level out: on `Array[DataValue] arrayValue` that
                # is the right line by luck, and on a multi-line signature it
                # is a line the offending type-arg does not appear on at all.
                # The arg's own span is narrower AND correct, so take its line
                # with it — passing the outer line beside the arg's column
                # would compose two different positions into one location.
                _report(2114, src, getattr(arg, "line", 0) or line, why, at=arg, detail=why)
        if judged:
            # The positive branch: every argument was
            # judged against its constraint, and every one satisfies it.
            _vouch_satisfied(t)


def _render_constraint(tc: "TypeConstraint") -> str:
    """Does:    renders a TypeConstraint compactly for a message: `T IS A, (B AND C), D (EXCEPT x)`.
    When:    _walk_typeref, for E2114.
    Expects: tc: the TypeConstraint.
    Returns: the text.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    computes the names an atom's `EXCEPT` list actually removes.
    When:    _type_satisfies_atom, for a GROUP atom.
    Expects: atom: the ConstraintAtom. symbols: the symbol tables, or None.
    Returns: every written name, plus, for a name that is a group, its members transitively.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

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
    """Does:    tests whether a type argument satisfies any one of a constraint's OR alternatives.
    When:    _walk_typeref; call_type_arg_diagnostics.
    Expects: arg: the TypeRef. tc: the TypeConstraint. symbols: the symbol tables.
    Returns: True when every atom of some alternative is satisfied; False otherwise, and for a
             constraint with no alternatives.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from the type hierarchy propagates.
    """
    for alt in tc.alternatives:
        if all(_type_satisfies_atom(arg, atom, symbols) for atom in alt.atoms):
            return True
    return False


def _type_satisfies_atom(arg: "TypeRef", atom: "ConstraintAtom", symbols) -> bool:
    """Does:    tests whether a type argument satisfies one constraint atom.
    When:    _type_satisfies_constraint; call_resolutions, for the primitive-interface rule.
    Expects: arg: the TypeRef. atom: the ConstraintAtom; a dependency's atom names its home module,
             so table lookups go by `(name, module)` key. symbols: the symbol tables, or None.
    Returns: True when: ARRAY and the argument is any array shape (an array satisfies nothing else);
             PRIMITIVE or BLITTABLE and the argument is in that set and not EXCEPTed; a
             concrete primitive name matched exactly; CLASS and the argument is
             a class or an interface; FOREIGN_TYPE and it is a FOREIGN_TYPE BIND
             handle; a value interface (Hashable, Equatable, Comparable, Cloneable) satisfied
             intrinsically by a copyable primitive (not `number` / `complex` for Hashable and
             Comparable; `decimal128` is), or Cloneable by a STRUCT; a GROUP whose
             transitive closure holds it, less _excluded_set; an interface it is, extends or
             reaches; a class it is or extends.
    Mutates: nothing.
    Fails:   returns False for a nameless argument, a move-only primitive (`opaque`) against a value
             interface, and anything that matches no rule.
    Errors:  none of its own; an error from the type hierarchy propagates.
    """
    arg_name = getattr(arg, "name", "")
    if not arg_name:
        return False
    # The atom's written spelling, for comparing against the fixed atoms; a
    # DEPENDENCY's template asked from a consumer names its home module on the
    # atom, so its table lookups go by `(name, module)` key
    # (the joined key is retired).
    atom_name = atom.qualified_name
    atom_key = (atom.name, atom.name_namespace) if atom.name_namespace else atom.name

    # An array is judged as an ARRAY, never as its element type: `int32[]`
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

    # A CONCRETE PRIMITIVE NAME is an atom in its own right:
    # `HASH IS int32, int64, uint32, uint64` states the positive list directly.
    # Without it, the only way to bound a type parameter to a handful of
    # primitives would be `PRIMITIVE (EXCEPT …)`, enumerating everything you
    # DON'T want, which is longer, has to be re-checked whenever a primitive is added,
    # and reads as the opposite of the intent.
    #
    # Matching is by EXACT NAME. Primitives have no subtyping, so there is no
    # widening to consider: `int32` admits `int32`. `EXCEPT` is not legal here
    # and E2112 already says so — a single name enumerates nothing to carve out.
    if primitives.is_primitive(atom_name):
        return arg_name == atom_name

    # CLASS — any reference type: a class, an abstract class or an INTERFACE.
    # Primitives/structs/enums use built-in operators, so they never satisfy
    # CLASS (that's the point: e.g. `Equatable[T] GIVEN T IS CLASS`). An
    # interface does: the kernel's `INTERFACE Dictionary[K,
    # V, H] EXTENDS … Equatable OF Dictionary[K, V, H]` hands Equatable an
    # interface, and reading CLASS as "in symbols.classes" would make the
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
        # decimal128 is the EXCEPTION: it is exact and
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

    # GROUP membership — arg's name is in the GROUP's TRANSITIVE member set. A member may itself be
    # a group, so `String` satisfies `Collectable` via `Text`; the closure retains both, so naming
    # either works.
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
        # Through an implemented interface's EXTENDS too: a class that is
        # Cloneable because its interface EXTENDS Cloneable satisfies `Cloneable`.
        return h.class_reaches_interface(arg_name, atom_key)

    # CLASS (abstract or concrete) — arg equals the class or extends it
    # transitively.
    if symbols is not None and symbols.is_class(atom_key):
        h = symbols.hierarchy or build_type_hierarchy(symbols)
        return h.class_is_or_extends(arg_name, atom_key)

    return False
