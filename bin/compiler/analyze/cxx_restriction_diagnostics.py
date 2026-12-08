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
#   Burn-the-ships slice 2.5 (2026-05-05). The `_cxx*` types wrap C++
#   stdlib primitives that aren't safe for general use — std::mutex /
#   std::condition_variable / std::atomic<T> / std::thread are non-
#   copyable and non-movable; std::string and the SSO types are
#   kernel-internal storage details.
#
#   `_validate_cxx_reserved_use(program, module_name)` walks every
#   TypeRef in the program (via `analyzer_support._iter_type_refs`) and
#   raises `ValueError` on the first `_cxx*` reference outside the
#   ENVZN kernel. It also iterates every class's EXTENDS / IMPLEMENTS
#   list — template tails stripped to the bare base name — and raises
#   if any of them target a `_cxx*` type.
#
#   Phase 8.8 (2026-05-26) retired the `_validate_cxxexception_inheritance`
#   partner check along with the `_cxxexception` alias itself; the kernel
#   `Error` class is now magic-by-name in the emitter (no surface EXTENDS
#   clause needed) and `std::exception` is its implicit C++ base.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entries (called from `analyze/pipeline_definition.build_pipeline()`)
#       _validate_cxx_reserved_use(program, module_name)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.cxx_restriction_diagnostics — `_cxx*` reserved-namespace use.

Burn-the-ships slice 2.5: the `_cxx*` reserved-namespace types wrap C++
stdlib primitives that are not safe for general use (non-copyable
mutexes, raw std::string storage, …). Outside the ENVZN kernel module
every use of a `_cxx*` type is a fatal error.

Phase 8.8 (2026-05-26) retired the `_cxxexception` alias and its partner
`_validate_cxxexception_inheritance` check; the kernel `Error` class is
now magic-by-name in the emitter, no Envzn-surface EXTENDS clause.

Extracted from `module_driver.py` (analyzer-pass / diagnostic-module
split). Wired into the pipeline by `analyze/pipeline_definition.build_pipeline()`.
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
    """Outside the ENVZN kernel, every use of a `_cxx*` type — as a
    class field, method parameter, return type, EXTENDS base,
    IMPLEMENTS interface, or local variable declaration — is a fatal
    error. The kernel itself has unrestricted access (those types are
    how it bridges to the C++ stdlib); consumer modules use the
    kernel-provided wrapper classes instead (`Mutex`, `Atomic[T]`, an
    `Error` subclass)."""
    if module_name == "ENVZN":
        # The kernel's unrestricted access is the rule's answer for every kernel
        # class: BASE_NOT_CXX holds there by definition (Phase 9 of 11, step 4).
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
    # THE ORDER USED TO NOT MATTER, which is why it was never made explicit:
    # `ClassDecl.extends` was a bare `str`, so a supertype name was INVISIBLE to
    # `_iter_type_refs` and E6060 was the only check that could see it. Adding
    # `extends_ref` / `implements_refs` as real TypeRefs on 2026-09-03 (for the
    # E2103 / E6007 carets) put the supertype into that walk for the first time,
    # and E6059 silently began shadowing E6060 — `e6060_cxxInheritance` failed
    # with "neither code was E6060". WIDENING WHAT A WALK CAN SEE CAN CHANGE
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
    # `CREATE _cxxmutex()` passed straight into a call declared no `_cxx*` type
    # anywhere, slipped past E6059, and failed at emit as the generic E9039
    # (Phase 7 of 11, step 14).
    # The BARE name is compared, qualifier or not: the parser stores a written
    # `ENVZN::` apart (Phase 8 step 4), so `CREATE ENVZN::_cxxmutex()` is caught
    # exactly like `CREATE _cxxmutex()` — before, the joined string matched no
    # entry of `_CXX_TYPES` and the qualified spelling slipped past E6059.
    for entry in index.nodes_of_kind(("CreateExpr", "PanicStmt", "RecoverClause")):
        node = entry.node
        named = getattr(node, "class_name", None) or getattr(node, "error_type", None) or ""
        bare = named.split("<", 1)[0].split("[", 1)[0]
        if bare in _CXX_TYPES and bare not in seen:
            seen.add(bare)
            _fire_6059(bare, module_name, entry.source_file or src, node)


def _fire_6059(name: str, module_name: str, file: str, at) -> None:
    """E6059 — a `_cxx*` type named outside the kernel, at `at` in `file`."""
    if ces._ces:
        ces._ces.report_fatal(6059, file, 0, 0, at=at)
    raise ValueError(
        f"Module '{module_name}' uses reserved type '{name}'. "
        f"`_cxx*` types are kernel-internal — they wrap C++ stdlib "
        f"primitives that aren't safe for general use. Use the "
        f"kernel-provided wrapper class instead (e.g. `Mutex` "
        f"for `_cxxmutex`, `Atomic[T]` for `_cxxatomic[T]`)."
    )


# Phase 8.8 (2026-05-26): `_validate_cxxexception_inheritance` retired.
# The `_cxxexception` reserved-type alias is gone; the kernel `Error`
# class is now magic-by-name in the emitter (no Envzn-surface EXTENDS
# clause) and acquires `std::exception` as its C++ base implicitly. Any
# `.ev` file mentioning `_cxxexception` post-Phase-8.8 hits the standard
# unknown-name diagnostic before reaching this layer. Diagnostic codes
# E6061 / E6062 retire alongside the function; the catalog entries can
# be removed in a follow-up doc-sweep.


def _check_cxx_inheritance(program: "Program", module_name: str, src: str = "", index=None) -> None:
    """E6060 — EXTENDS / IMPLEMENTS a `_cxx*` type.

    Split out of `_validate_cxx_reserved_use` on 2026-09-03 so it runs BEFORE
    that function's general E6059 TypeRef walk; the ordering note lives there.
    An INTERFACE's EXTENDS list is a supertype position too: only classes were
    checked, so an interface extending a `_cxx*` type got the general E6059
    instead (Phase 7 of 11, step 14)."""
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(("ClassDecl", "InterfaceDecl")):
        c = entry.node
        # Every supertype edge, as the ref the parser recorded for it: EXTENDS (a
        # class's one parent, an interface's several), then a class's IMPLEMENTS.
        bases = parent_refs(c) + class_interface_refs(c)
        for base in bases:
            bare = qualified_edge_name(base)  # M1: an instance keeps its whole name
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
        # The positive branch (Phase 9 of 11, step 4): no edge names a `_cxx*` type.
        if type(c).__name__ == "ClassDecl":
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(c):
                from compiler.analyze.acceptance.obligations import BASE_NOT_CXX
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, c, BASE_NOT_CXX, "cxx_restriction")
