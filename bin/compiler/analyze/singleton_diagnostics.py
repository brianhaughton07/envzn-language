# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/singleton_diagnostics.py — SINGLETON CLASS structural diagnostics
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.singleton_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Enforce the four post-parse structural rules for `SINGLETON CLASS`
#   declarations. A `SINGLETON CLASS` is a stateless single-instance actor;
#   it has no data fields at all in v1 (constants belong on a NAMESPACE), no
#   mutable state, no inheritance, and no INIT().
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Rule (a) — "SINGLETON applies only to CLASS, not ABSTRACT CLASS / ENUM /
#   INTERFACE / STRUCT" — is enforced at parse time as E1099 in
#   the parser (parse/parser/decl_class.py). The remaining four rules fire here:
#
#     (b) E1100 — any data field declared in a SINGLETON CLASS (no fields v1)
#     (c) E1101 — METHOD in a SINGLETON CLASS uses MODIFY
#     (d) E1102 — SINGLETON CLASS has EXTENDS, or a non-SINGLETON class
#                 EXTENDS a SINGLETON
#     (e) E1103 — SINGLETON CLASS declares INIT()
#
#   Pure structural pass over `program.classes` — no expression typing
#   required. Wired into the analyzer pipeline immediately after symbol-table
#   build, so failures fire before any later semantic phases.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_singleton(program, src)      — public entry; iterates classes
#   _check_singleton_class(cls, src)      — enforces (b), (c), (d-1), (e)
# ─────────────────────────────────────────────────────────────────────────────
"""SINGLETON CLASS structural diagnostics.

A `SINGLETON CLASS` is a stateless single-instance class. Rule (a)
("SINGLETON applies only to CLASS, not ABSTRACT CLASS / ENUM / INTERFACE
/ STRUCT") fires at parse time as E1099. The remaining four rules fire
here:

  (b) E1100 — any data field declared in a SINGLETON CLASS (no fields v1)
  (c) E1101 — METHOD in a SINGLETON CLASS uses MODIFY
  (d) E1102 — SINGLETON CLASS has EXTENDS, or a non-SINGLETON class
              EXTENDS a SINGLETON
  (e) E1103 — SINGLETON CLASS declares INIT()

Pure structural over `program.classes` — no expression typing required.
Wired into the analyzer pipeline immediately after symbol-table build,
so failures fire before any later semantic phases.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.supertype_edges import class_parent_ref, qualified_edge_name, render_edge

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def kernel_state_singleton(cls, module_name: str) -> bool:
    """Does:    tests whether a class is a kernel-state singleton: one that holds the kernel's
             runtime state and so may declare fields, an INIT and MODIFY methods.
    When:    diagnose_singleton, before checking a SINGLETON; object_shape_proofs; and
             test_raw_thread.
    Expects: cls: a ClassDecl. module_name: the module being built.
    Returns: True when the module is ENVZN, the class is INTERNAL, and every data field is
             PRIVATE and not CONSTANT (so a class with no fields qualifies); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    E1100 / E1103 / E1101 do not apply to such a class. The rule is
    structural, never a list of names: INTERNAL keeps the state out of every developer's
    sight, the kernel is the only module (as UNION's E6062), and all-PRIVATE is the SHARED
    CLASS monitor's shape (E2116), whose locking is likewise the author's in V1 (I.H(e)).
    First user: ThreadHandoff, the raw thread's registry. Developer singletons stay stateless
    until V2.
    """
    return (
        module_name == "ENVZN"
        and getattr(cls, "is_internal", False)
        and all("PRIVATE" in (f.modifiers or ()) and not f.is_constant for f in cls.fields or ())
    )


def diagnose_singleton(program: "Program", src: str = "", module_name: str = "") -> None:
    """Does:    enforces the SINGLETON CLASS structural rules on every SINGLETON, rejects any
             class that EXTENDS a SINGLETON, and vouches SINGLETON_NOT_INHERITED where that
             holds.
    When:    the analyzer pipeline's singleton pass (pipeline_definition); also
             test_object_shape_proofs, test_oop_family_reach and the obligation-applicability
             test.
    Expects: program: the parsed Program; its `symbols` tables, when present, resolve a parent
             another module declares. src: the source file for diagnostics. module_name: the
             module being built, for kernel_state_singleton.
    Returns: nothing.
    Mutates: the verdict ledger: SINGLETON_NOT_INHERITED on a class with an entry that has no
             parent, a parent this module declares, or a parent found through the tables that
             is no SINGLETON.
    Fails:   does nothing for a program with no SINGLETON and no EXTENDS.
    Errors:  E1102 for a non-SINGLETON class whose parent (local, or found through the tables)
             is a SINGLETON; fatal, so the build fails. The per-class rules' errors come from
             _check_singleton_class. With no CES engine, a ValueError.
    """
    classes = getattr(program, "classes", []) or []

    # Build a quick name → ClassDecl map to resolve `extends` targets.
    by_name = {c.name: c for c in classes}

    for cls in classes:
        if cls.is_singleton:
            _check_singleton_class(cls, src, kernel_state_singleton(cls, module_name))

        # Rule (d) part 2: a non-SINGLETON class extending a SINGLETON.
        # (Rule (d) part 1 — a SINGLETON declaring EXTENDS — is checked
        # inside _check_singleton_class.)
        parent_ref = class_parent_ref(cls)
        if parent_ref is not None:
            # The parent without its arguments (`Foo[T]` → `Foo`; M1: an instance stays whole).
            bare = qualified_edge_name(parent_ref)
            # A parent another module declares is judged too, through the tables.
            parent = by_name.get(bare) or _tables_parent(program, cls)
            if parent is not None and parent.is_singleton and not cls.is_singleton:
                if ces._ces:
                    ces._ces.report_fatal(1102, src, 0, 0, at=cls)
                raise ValueError(
                    f"Class `{cls.name}` declares `EXTENDS {render_edge(parent_ref)}`, but "
                    f"`{bare}` is a SINGLETON CLASS — SINGLETON classes may not "
                    f"be inherited (and may not inherit). "
                    f"See ENVZN_CONSTITUTION.md §Singleton Classes."
                )
        # The positive branch: no parent, or one this module
        # declares and that is no SINGLETON. A parent from another module is not
        # judged here, so it proves nothing.
        if (
            parent_ref is None
            or by_name.get(qualified_edge_name(parent_ref)) is not None
            or _foreign_parent_is_not(program, cls, "is_singleton")
        ):
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(cls):
                from compiler.analyze.acceptance.obligations import SINGLETON_NOT_INHERITED
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, cls, SINGLETON_NOT_INHERITED, "singleton")


def _check_singleton_class(cls, src: str, holds_kernel_state: bool = False) -> None:
    """Does:    enforces the rules on one SINGLETON CLASS: no EXTENDS (d, part 1), no data
             field (b), no MODIFY method (c), no INIT (e).
    When:    diagnose_singleton, for each class with is_singleton set.
    Expects: cls: a SINGLETON ClassDecl. src: the source file. holds_kernel_state: True for a
             kernel-state singleton (kernel_state_singleton), which is held to (d) only.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E1102 for an EXTENDS, E1100 for the first field (CONSTANT or not), E1101 for the
             first MODIFY method, E1103 for an INIT (the caret on that INIT); each is fatal, so
             the build fails. With no CES engine, a ValueError.
    """
    # Rule (d) part 1: SINGLETON CLASS may not declare EXTENDS.
    parent_ref = class_parent_ref(cls)
    if parent_ref is not None:
        if ces._ces:
            ces._ces.report_fatal(1102, src, 0, 0, at=cls)
        raise ValueError(
            f"SINGLETON CLASS `{cls.name}` declares `EXTENDS {render_edge(parent_ref)}`, "
            f"but SINGLETON classes may not inherit from any class. "
            f"See ENVZN_CONSTITUTION.md §Singleton Classes."
        )

    # Rule (b): no data fields at all (v1). A SINGLETON is a stateless
    # actor — behaviour only, no instance state. Constants + constant
    # arrays belong on a NAMESPACE (the data-bearing, instance-free host);
    # a SINGLETON carries neither variable nor CONSTANT fields in v1.
    # (v2+ may admit thread-safe fields — out of scope.)
    if holds_kernel_state:
        return
    for f in cls.fields or []:
        if ces._ces:
            ces._ces.report_fatal(1100, src, 0, 0, at=f)
        kind = "CONSTANT " if f.is_constant else ""
        raise ValueError(
            f"SINGLETON CLASS `{cls.name}` declares {kind}field "
            f"`{f.name}` — a SINGLETON is a stateless actor with no data "
            f"fields in v1. For constants + functions use a NAMESPACE "
            f"(`NAMESPACE {cls.name} {{ ... }}`); otherwise remove SINGLETON. "
            f"See ENVZN_CONSTITUTION.md §Singleton Classes."
        )

    # Rule (c): no METHOD declared with MODIFY.
    for m in cls.methods or []:
        if m.is_modify:
            if ces._ces:
                ces._ces.report_fatal(1101, src, 0, 0, at=m)
            raise ValueError(
                f"SINGLETON CLASS `{cls.name}` declares MODIFY METHOD "
                f"`{m.name}` — SINGLETON classes have no mutable instance "
                f"state, so MODIFY is meaningless. Remove MODIFY from the "
                f"method declaration. "
                f"See ENVZN_CONSTITUTION.md §Singleton Classes."
            )

    # Rule (e): no INIT() declarations.
    if cls.init is not None or cls.extra_inits:
        # The caret goes on the INIT. It went on `m` — the method loop's last
        # binding — which pointed at a METHOD, and was unbound (NameError) on a
        # SINGLETON with an INIT and no METHOD at all.
        first_init = cls.init if cls.init is not None else cls.extra_inits[0]
        if ces._ces:
            ces._ces.report_fatal(1103, src, getattr(first_init, "line", 0) or 0, 0, at=first_init)
        raise ValueError(
            f"SINGLETON CLASS `{cls.name}` declares INIT() — SINGLETON "
            f"classes have no instance lifecycle to initialise (CONSTANTs "
            f"initialise at declaration). Remove the INIT() declaration. "
            f"See ENVZN_CONSTITUTION.md §Singleton Classes."
        )


def _tables_parent(program, cls):
    """Does:    finds the class `cls` EXTENDS through the symbol tables, in any module.
    When:    diagnose_singleton, for a parent this module does not declare; and
             _foreign_parent_is_not.
    Expects: program: the Program, possibly carrying `symbols`. cls: a ClassDecl.
    Returns: the parent's declaration; None when the program has no tables or the tables do
             not resolve it.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.common.supertype_edges import parent_declaration

    tables = getattr(program, "symbols", None)
    return parent_declaration(cls, tables) if tables is not None else None


def _foreign_parent_is_not(program, cls, flag: str) -> bool:
    """Does:    tests whether the parent found through the symbol tables lacks a flag: the
             positive branch for a parent this module does not hold.
    When:    diagnose_singleton, deciding whether to vouch SINGLETON_NOT_INHERITED, with flag
             "is_singleton".
    Expects: program: the Program. cls: a ClassDecl. flag: the attribute to test.
    Returns: True when a parent is found and its `flag` is false or missing; False when no
             parent is found or the flag is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    parent = _tables_parent(program, cls)
    return parent is not None and not getattr(parent, flag, False)
