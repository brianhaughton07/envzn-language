# compiler/analyze/entry_point_diagnostics.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""E9036 / E9037 / E9069 — the class the entry point names must exist, IMPLEMENT TaskStarter or
TaskStarterWithOptions, and declare no INIT: the runtime constructs it (I.N.c.v). An
analyzer pass: it reads the analyzed
program. It lives in analyze/, not driver/, so the pass list imports nothing from driver/."""

from __future__ import annotations

from pathlib import Path

from compiler.common import ces
from compiler.common.ast_nodes import EntryPoint
from compiler.common.ast_nodes import Program
from compiler.common.supertype_edges import supertype_interface_refs


def _validate_entry_class(entry_point: EntryPoint, program: "Program", manifest_path: Path) -> None:
    """Does:    checks the class the entry point names against the analyzed program: it must exist,
             IMPLEMENT TaskStarter or TaskStarterWithOptions, and declare no INIT (I.N.c.v).
    When:    the analyzer pipeline's entry checks (pipeline_definition._entry_checks), only when the
             module declares an entry point; by then the program's classes, methods and IMPLEMENTS
             lists are filled in.
    Expects: entry_point: the module's EntryPoint, naming the class. program: the analyzed Program.
             manifest_path: the module manifest, the location reported when the fault has no node of
             its own.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never; every fault is fatal.
    Errors:  E9036 when no class has that name; E9037 when the class implements neither starter (a
             template instance is matched by its template's bare name); E9069 at the first INIT it
             declares, primary or extra. Each is fatal, so the build fails: a malformed entry class
             is a misconfiguration the user must fix before the binary can run. With no CES engine,
             a ValueError carrying the same fault.
    """
    entry_class = next(
        (c for c in program.classes if c.name == entry_point.class_name),
        None,
    )
    if entry_class is None:
        if ces._ces:
            ces._ces.report_fatal(9036, str(manifest_path), 0, 0)
        raise ValueError(
            f"the entry point names class '{entry_point.class_name}' but "
            f"no such class exists in this module. "
            f"See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    # A template's instance ref (`TaskStarterWithOptions OF GreetOptions`, after
    # monomorphization) keeps the template's bare name in `origin[0]`.
    heads = {
        (r.origin[0] if r.origin else r.name).split("<", 1)[0].split("::")[-1]
        for r in supertype_interface_refs(entry_class)
    }
    starters = {"TaskStarter", "TaskStarterWithOptions"} & heads
    if not starters:
        if ces._ces:
            ces._ces.report_fatal(
                9037,
                str(manifest_path),
                0,
                0,
                detail="IMPLEMENTS TaskStarter, or TaskStarterWithOptions OF <its options class>",
            )
        raise ValueError(
            f"Entry class '{entry_class.name}' must IMPLEMENTS TaskStarter or "
            f"TaskStarterWithOptions. See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    # Program-entry design: the runtime constructs the entry class,
    # so it declares no INIT at all. A program that needs its arguments asks for them as
    # the options class of TaskStarterWithOptions, never through a constructor.
    inits = [
        i
        for i in (entry_class.init, *(getattr(entry_class, "extra_inits", []) or []))
        if i is not None
    ]
    if inits:
        first = inits[0]
        if ces._ces:
            line, col = ces.span_of(first)[:2]
            ces._ces.report_fatal(
                9069,
                ces.file_of(first) or str(manifest_path),
                line,
                col,
                at=first,
                detail=f"class {entry_class.name}: remove the INIT",
            )
        raise ValueError(
            f"Entry class '{entry_class.name}' declares an INIT; the runtime "
            f"constructs it. See ENVZN_CONSTITUTION.md §I.N.c.v."
        )
    return
