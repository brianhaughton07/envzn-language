# compiler/analyze/entry_point_diagnostics.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""E9036 / E9037 / E9069 — the class the entry point names must exist, IMPLEMENT TaskStarter or
TaskStarterWithOptions, and declare no INIT: the runtime constructs it (§21, program-entry design). An analyzer pass: it reads the analyzed
program. Moved back into analyze/ from driver/manifests.py in Phase 4 of 11 of the compiler stage
restructure, so the pass list imports nothing from driver/."""

from __future__ import annotations

from pathlib import Path

from compiler.common import ces
from compiler.common.ast_nodes import EntryPoint
from compiler.common.ast_nodes import Program
from compiler.common.supertype_edges import supertype_interface_refs


def _validate_entry_class(entry_point: EntryPoint, program: "Program", manifest_path: Path) -> None:
    """Validate the entry class the entry point declares against the
    parsed + analyzed program AST. Fires CES fatals 9036/9037/9069
    on the §21 semantic constraints.

    Called from `compile_module` after `analyze_module` runs, so the
    program's classes / methods / implements lists are fully populated.
    Always-fatal — a malformed entry class is a misconfiguration the
    user must fix before the binary can run."""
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
            f"See ENVZN_CONSTITUTION.md §21."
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
            f"TaskStarterWithOptions. See ENVZN_CONSTITUTION.md §21."
        )
    # Program-entry design (Brian, 2026-10-30): the runtime constructs the entry class,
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
            f"constructs it. See ENVZN_CONSTITUTION.md §21."
        )
    return
    # DEAD-CANDIDATE 2026-10-30 program-entry-design: E9038 required INIT(String[] argv); the
    # entry class now declares no INIT at all (E9069 above).
    # # INIT(String[] argv): the primary INIT or an entry in extra_inits
    # # whose params list is exactly `[Param(name=*, type=TypeRef(name='String',
    # # is_array=True))]`.
    # candidate_inits = []
    # if entry_class.init is not None:
    #     candidate_inits.append(entry_class.init)
    # candidate_inits.extend(getattr(entry_class, "extra_inits", []) or [])
    #
    # def matches_argv_signature(init_decl) -> bool:
    #     """Return True if `init_decl` accepts a single `String[] argv` parameter."""
    #     ps = getattr(init_decl, "params", None) or []
    #     if len(ps) != 1:
    #         return False
    #     p = ps[0]
    #     t = getattr(p, "type", None)
    #     return (t is not None and t.name == "String" and getattr(t, "is_array", False))
    #
    # if not any(matches_argv_signature(i) for i in candidate_inits):
    #     if ces._ces:
    #         ces._ces.report_fatal(9038, str(manifest_path), 0, 0)
    #     raise ValueError(
    #         f"Entry class '{entry_class.name}' must declare INIT(String[] argv). "
    #         f"See ENVZN_CONSTITUTION.md §21."
    #     )
