# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cxx_restriction_diagnostics.py — `_cxx*` reserved-namespace policy
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cxx_restriction_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Restrict the `_cxx*` reserved-namespace types to the ENVZN kernel
#   module. Consumer modules must use the kernel-provided wrapper
#   classes (`Mutex`, `Atomic[T]`, `Error` subclasses).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   The `_cxx*` types wrap C++
#   stdlib primitives that aren't safe for general use — std::mutex /
#   std::condition_variable / std::atomic<T> / std::thread are non-
#   copyable and non-movable; std::string and the SSO types are
#   kernel-internal storage details.
#
#   `_validate_cxx_reserved_use(program, module_name)` walks every
#   TypeRef in the program (via `analyze.support._iter_type_refs`) and
#   reports E6059, fatal, on the first `_cxx*` reference outside the
#   ENVZN kernel. It also iterates every class's EXTENDS / IMPLEMENTS
#   list — template tails stripped to the bare base name — and reports
#   E6060 if any of them target a `_cxx*` type. With no CES engine (the
#   pass-unit harness) each raises `ValueError` instead.
#
#   There is no `_cxxexception` alias and no partner inheritance check; the kernel
#   `Error` class is now magic-by-name in the emitter (no surface EXTENDS
#   clause needed) and `std::exception` is its implicit C++ base.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entries (called from `analyze/pipeline_definition.build_pipeline()`)
#       _validate_cxx_reserved_use(program, module_name)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.cxx_restriction_diagnostics — `_cxx*` reserved-namespace use.

The `_cxx*` reserved-namespace types wrap C++
stdlib primitives that are not safe for general use (non-copyable
mutexes, raw std::string storage, …). Outside the ENVZN kernel module
every use of a `_cxx*` type is a fatal error.

There is no `_cxxexception` alias and no partner inheritance check; the
kernel `Error` class is magic-by-name in the emitter, with no Envzn-surface
EXTENDS clause.

Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.analyze.templates import uses as template_uses

from compiler.analyze.control_flow_scope import index_for
from compiler.common import ces
from compiler.common.ces import file_of, span_of
from compiler.analyze.support import _iter_type_refs
from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_TYPES
from compiler.common.supertype_edges import class_interface_refs, parent_refs, qualified_edge_name

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _validate_cxx_reserved_use(
    program: "Program", module_name: str, src: str = "", index=None
) -> None:
    """Does:    rejects any use of a `_cxx*` reserved type outside the ENVZN kernel: a field,
             parameter, return type, EXTENDS base, IMPLEMENTS interface, local declaration,
             or a type named by a string (a CREATE target, a PANIC class, a RECOVER type).
    When:    the analyzer pipeline's cxx-restriction pass (pipeline_definition); also
             test_passes, test_foreign_family_reach and test_templates_home_exemptions.
    Expects: program: the analyzed Program. module_name: the module being built; "ENVZN" is
             the kernel. src: the fallback source file. index: the node index, or None to
             build one.
    Returns: nothing.
    Mutates: the verdict ledger: BASE_NOT_CXX vouched on every kernel class, and on every
             kernel template instance analyzed in another module, which keeps the kernel's
             access (D-a). Through _check_cxx_inheritance, on every clean non-kernel class.
    Fails:   does nothing for the kernel, beyond the vouching.
    Errors:  E6060 first (through _check_cxx_inheritance), then E6059 for the first `_cxx*`
             name met; each is fatal, so the build fails. With no CES engine, a ValueError.

    The kernel has unrestricted access because those types are how it bridges to the C++
    stdlib; consumer modules use the kernel-provided wrapper classes instead (`Mutex`,
    `Atomic[T]`, an `Error` subclass). A qualified `ENVZN::_cxxmutex` is caught like the bare
    name: the parser stores the written `ENVZN::` apart. The string-named sites are checked
    because otherwise `CREATE _cxxmutex()` slips past E6059 and fails at emit as the generic
    E9039.
    """
    if module_name == "ENVZN":
        # The kernel's unrestricted access is the rule's answer for every kernel
        # class: BASE_NOT_CXX holds there by definition.
        _ledger = getattr(program, "verdict_ledger", None)
        if _ledger is not None:
            from compiler.analyze.acceptance.obligations import BASE_NOT_CXX
            from compiler.analyze.acceptance.proof import vouch

            for c in program.classes:
                if _ledger.has_entry(c):
                    vouch(program, c, BASE_NOT_CXX, "cxx_restriction")
        return
    # D-a: a kernel template's instance is the kernel's code wherever it is analyzed.
    view = template_uses.without_home(program, "ENVZN")
    if view is not program:
        # Those kernel instances keep the kernel's unrestricted access: BASE_NOT_CXX
        # holds for them as for every kernel class.
        _ledger = getattr(program, "verdict_ledger", None)
        if _ledger is not None:
            from compiler.analyze.acceptance.obligations import BASE_NOT_CXX
            from compiler.analyze.acceptance.proof import vouch
            from compiler.common.ast_node_index import NodeSet

            kept = NodeSet(view.classes)
            for c in program.classes:
                if (
                    c not in kept
                    and _ledger.has_entry(c)
                    and BASE_NOT_CXX.name in _ledger.entry_of(c).outstanding
                ):
                    vouch(program, c, BASE_NOT_CXX, "cxx_restriction")
        program, index = view, None
    # SPECIFIC BEFORE GENERAL. The class-bases check (E6060, "cannot EXTENDS /
    # IMPLEMENTS a `_cxx*` type") runs FIRST, because the TypeRef walk below
    # reports the general E6059 and `report_fatal` ends the pass — whichever
    # runs first is the only code the developer sees.
    #
    # The supertype names are real TypeRefs (`extends_ref` / `implements_refs`,
    # for the E2103 / E6007 carets), so the TypeRef walk sees them too, and run
    # first it would shadow E6060 with E6059. WIDENING WHAT A WALK CAN SEE CAN CHANGE
    # WHICH OF TWO DIAGNOSTICS WINS; make the precedence explicit, not
    # incidental.
    index = index_for(program, index, src)
    _check_cxx_inheritance(program, module_name, src, index)
    seen: set[str] = set()
    for tr in _iter_type_refs(program):
        if tr.name in _CXX_TYPES and tr.name not in seen:
            seen.add(tr.name)
            _fire_6059(tr.name, module_name, file_of(tr) or src, tr)
    # A type can also be named by a STRING, not a TypeRef — a CREATE target, a
    # PANIC class, a RECOVER type — and the TypeRef walk above cannot see those.
    # Unchecked, `CREATE _cxxmutex()` passes straight into a call declared no
    # `_cxx*` type anywhere, slips past E6059, and fails at emit as the generic
    # E9039.
    # The BARE name is compared, qualifier or not: the parser stores a written
    # `ENVZN::` apart, so `CREATE ENVZN::_cxxmutex()` is caught exactly like
    # `CREATE _cxxmutex()`; a joined string would match no entry of `_CXX_TYPES`.
    for entry in index.nodes_of_kind(("CreateExpr", "PanicStmt", "RecoverClause")):
        node = entry.node
        named = getattr(node, "class_name", None) or getattr(node, "error_type", None) or ""
        bare = named.split("<", 1)[0].split("[", 1)[0]
        if bare in _CXX_TYPES and bare not in seen:
            seen.add(bare)
            _fire_6059(bare, module_name, entry.source_file or src, node)


def _fire_6059(name: str, module_name: str, file: str, at) -> None:
    """Does:    reports E6059, a `_cxx*` type named outside the kernel.
    When:    _validate_cxx_reserved_use, at the first use of each reserved name.
    Expects: name: the reserved type's bare name. module_name: the module being built. file:
             the source file. at: the node to span.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6059, fatal, so the build fails; the CES engine anchors it on `at` at line 0.
             With no engine, a ValueError naming the wrapper class to use instead.
    """
    if ces._ces:
        ces._ces.report_fatal(6059, file, 0, 0, at=at)
    raise ValueError(
        f"Module '{module_name}' uses reserved type '{name}'. "
        f"`_cxx*` types are kernel-internal — they wrap C++ stdlib "
        f"primitives that aren't safe for general use. Use the "
        f"kernel-provided wrapper class instead (e.g. `Mutex` "
        f"for `_cxxmutex`, `Atomic[T]` for `_cxxatomic[T]`)."
    )


# No `_cxxexception` inheritance check: there is no `_cxxexception` reserved-type alias;
# the kernel `Error` class is magic-by-name in the emitter (no Envzn-surface EXTENDS
# clause) and acquires `std::exception` as its C++ base implicitly. Any `.ev` file
# mentioning `_cxxexception` hits the standard unknown-name diagnostic before reaching
# this layer. Diagnostic codes E6061 / E6062 are retired with the check.


def _check_cxx_inheritance(program: "Program", module_name: str, src: str = "", index=None) -> None:
    """Does:    rejects a class or interface whose EXTENDS or IMPLEMENTS names a `_cxx*` type,
             and vouches BASE_NOT_CXX on each class that names none.
    When:    _validate_cxx_reserved_use, before its general E6059 walk; also
             test_object_shape_proofs.
    Expects: program: the analyzed Program. module_name: the module, for the message. src: the
             fallback source file. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger: BASE_NOT_CXX on each clean ClassDecl that has an entry.
    Fails:   does nothing when no class or interface has a `_cxx*` supertype.
    Errors:  E6060, fatal, so the build fails, anchored on the supertype ref itself (a
             ClassDecl span covers the whole body; a multi-line ref drops the span). With no
             CES engine, a ValueError.

    Kept apart from `_validate_cxx_reserved_use` so it runs BEFORE that function's
    general E6059 TypeRef walk; the ordering note lives there. An INTERFACE's EXTENDS list is
    a supertype position too, so an interface extending a `_cxx*` type gets E6060, not the
    general E6059.
    """
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(("ClassDecl", "InterfaceDecl")):
        c = entry.node
        # Every supertype edge, as the ref the parser recorded for it: EXTENDS (a
        # class's one parent, an interface's several), then a class's IMPLEMENTS.
        bases = parent_refs(c) + class_interface_refs(c)
        for base in bases:
            bare = qualified_edge_name(base)  # an instance keeps its whole name
            if bare in _CXX_TYPES:
                if ces._ces:
                    # SPANS PROTOCOL: anchor on the supertype REF itself — a
                    # ClassDecl span covers the whole class body.
                    _at = base
                    _ln, _col, _eln, _ = span_of(_at)
                    ces._ces.report_fatal(
                        6060,
                        file_of(_at) or entry.source_file or src,
                        _ln,
                        _col,
                        detail=f"`{bare}` is kernel-internal; use the kernel wrapper class instead",
                        at=(None if (_eln and _ln and _eln > _ln) else _at),
                    )
                raise ValueError(
                    f"Class '{c.name}' in module '{module_name}': "
                    f"EXTENDS/IMPLEMENTS '{bare}' is forbidden — `_cxx*` "
                    f"types are kernel-internal. Only the ENVZN kernel "
                    f"may use them directly."
                )
        # The positive branch: no edge names a `_cxx*` type.
        if type(c).__name__ == "ClassDecl":
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(c):
                from compiler.analyze.acceptance.obligations import BASE_NOT_CXX
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, c, BASE_NOT_CXX, "cxx_restriction")
