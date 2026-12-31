# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/entry_options_diagnostics.py — E9075: `given(name)` on an
# options class names a declared option, as a string literal.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.entry_options_diagnostics
#
# The compiler writes `given(name)` on the options class of a
# `TaskStarterWithOptions OF T` entry (analyze/entry_options.synthesize): whether
# the option whose word is `name` appeared on the command line. A name the
# options do not declare has no answer — the kernel's isSet halts on one — so
# the call is checked where it is written: its argument is a string literal, and
# the literal is one of the words synthesize recorded on the class
# (`ClassDecl.entry_option_words`). Constitution I.N(c.v).
#
# Raises: E9075 (a `given` argument that is not a string literal, or a literal
# that names no declared option, with the closest declared word suggested).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import ces

_GIVEN = "given"


def _class_of_type(resolved):
    """Does:    reads the declared class a receiver's type names, through a REFERENCE.
    When:    diagnose_given_calls, on each `given` call's receiver.
    Expects: resolved: the receiver's resolved type, or None.
    Returns: the TypeId of the CLASS the type is or refers to; None for any other type.
    Mutates: nothing.
    Fails:   returns None for an untyped receiver or one that is not a class.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind

    if resolved is None:
        return None
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    if resolved.kind is not TypeKind.CLASS:
        return None
    return resolved.decl


def _enclosing_class(entry):
    """Does:    finds the class a node is written in.
    When:    diagnose_given_calls, for an implicit-self `given(...)` call.
    Expects: entry: a node-index entry.
    Returns: the innermost enclosing ClassDecl; None outside a class.
    Mutates: nothing.
    Fails:   returns None outside a class.
    Errors:  never.
    """
    return next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )


def diagnose_given_calls(program, context) -> None:
    """Does:    checks every `given(...)` call on an options class: its one argument must be a string
             literal naming a declared option word (`path`, `no-inline`, `window.cols`).
    When:    the analyzer pipeline's `entry_options_given` pass (pipeline_definition), after the
             expression types are resolved.
    Expects: program: the analyzed Program, with expr_resolved_types; its options class carries
             `entry_option_words` from analyze/entry_options.synthesize. context: the pass
             context; its node_index is read.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine, no node index, or no options class in the module;
             skips a call whose receiver is not an options class of this module, and a call with
             another number of arguments (the call-site checker's).
    Errors:  E9075 (Constitution I.N(c.v)) at the argument when it is not a string literal, or is
             a literal naming no declared option; the detail names what was passed and, for a
             near miss, the closest declared word. The error stops the pass, so the build fails.
    """
    if not ces._ces:
        return
    index = context.node_index
    module = getattr(program, "module_name", None)
    options = {
        c.name: c
        for c in program.classes or []
        if getattr(c, "entry_option_words", None) is not None
    }
    if not options:
        return
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.common.c_catalog import _nearest

    src = getattr(program, "source_file", "") or ""
    for entry in index.nodes_of_kind("MethodCallExpr"):
        node = entry.node
        if node.method != _GIVEN or len(node.args or []) != 1:
            continue
        if node.obj is None:
            cls = _enclosing_class(entry)
            if cls is None or cls.name not in options:
                continue
        else:
            decl = _class_of_type(proven_type(program, node.obj))
            if decl is None or decl.name not in options:
                continue
            if module and decl.module != module:
                continue
            cls = options[decl.name]
        words = tuple(cls.entry_option_words or ())
        arg = node.args[0]
        declared = ", ".join(words) or "none"
        if type(arg).__name__ != "StringLit":
            detail = (
                f"{cls.name}->given() was passed an expression, not a string literal; "
                f"write the option's word in quotes (its options: {declared})"
            )
        elif arg.value not in words:
            near = _nearest(arg.value, words)
            detail = f'"{arg.value}" is not an option of {cls.name}{near} (its options: {declared})'
        else:
            continue
        ces._ces.report_error(
            9075,
            getattr(arg, "source_file", "") or getattr(node, "source_file", "") or src,
            getattr(arg, "line", 0) or getattr(node, "line", 0) or 0,
            getattr(arg, "col", 0) or getattr(node, "col", 0) or 0,
            at=arg if getattr(arg, "line", 0) else node,
            detail=detail,
        )
