# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/snapshot.py — SnapshotMixin — debug SNAPSHOT / STACKTRACE / failure-dump emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

# DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
# (Only the commented-out renderer below used these.)
# from compiler.cxx_emit import names as nm
# from compiler.common.resolved_type import TypeKind, RefShape


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class SnapshotMixin(_MixinBase):
    # §28.7 SNAPSHOT / STACKTRACE and the ASSERT / UNREACHABLE! failure dump. build_ir
    # lowers each into a statement list on the node (`dump`: calls into the kernel's
    # DebugDump namespace, snapshot-stacktrace-c-design §4.2) and this backend emits
    # that list through the ordinary statement emitter when `-debug` is on, and
    # nothing otherwise.
    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # # §28.7 SNAPSHOT renderer (port of emit/emitter.py:_snapshot_emit_value /
    # # _emit_stmt_SnapshotStmt, retargeted from AST TypeRef → ResolvedType). The
    # # in-scope bindings are computed by build_ir (_capture_scope) and carried on
    # # IrSnapshot.bindings; this just renders them. text types print their value
    # # (quoted); POD primitives via _ev_snapshot_render; collections summarise via
    # # _ev_snapshot_coll; user class objects recurse field-by-field (A.2); dep /
    # # kernel classes + max-depth + cycles fall back to the `@ClassName` handle.
    # _SNAPSHOT_TEXT_TYPES = frozenset({"String", "DynamicString"})
    # _SNAPSHOT_SEQ_TYPES = frozenset({
    #     "LinkedList", "Array", "Stack", "Queue", "Deque", "SortedList", "Set"})
    # _SNAPSHOT_MAP_TYPES = frozenset({
    #     "ChainedHashDictionary", "RedBlackTreeDictionary", "Dictionary"})
    # _SNAPSHOT_MAX_DEPTH = 4
    # SNAPSHOT / STACKTRACE (§28.7) ride the INSTRUMENTATION axis (`-debug`),
    # decoupled from build posture (`-prod`) by the build-mode two-axis model
    # (#5, build-mode-design.md §7). A default build (no `-debug`) emits nothing
    # — keeping golden byte-identical — but `-prod -debug` (the "observable
    # release" / profiling cell) IS now active: optimized AND instrumented.
    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # # #69 P5b: the LEXICALLY enclosing LABEL names, outermost-first. Maintained
    # # by _s_IrLoop / _s_IrBlock while walking. A class attribute so every mixin
    # # in the composition shares one list without an __init__ hook.
    # _label_chain: list = []
    #
    # def _label_chain_text(self) -> str:
    #     """`labels: outer > inner`, or "" when not inside any labelled block.
    #     Static text: the chain is a LEXICAL fact the emitter already knows, so
    #     this needs no runtime structure and no kernel support — deliberately not
    #     a second `_ev_frame_guard`, which would mean a C++ shim and a kernel
    #     conversation for something the compiler can just write down."""
    #     if not self._label_chain:
    #         return ""
    #     return " > ".join(self._label_chain)
    def _debug_stmts_active(self) -> bool:
        """§28.7 SNAPSHOT / STACKTRACE + per-method frame-guard gate: emit
        whenever instrumentation (`-debug`) is on, INDEPENDENT of posture
        (`-prod`). This makes the profiling cell (`-prod -debug`) reachable
        (#5). A default build (no `-debug`) still emits nothing, so golden
        stays byte-identical; only the `-prod -debug` cell changes."""
        return self.ir.target.debug_build

    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # def _snapshot_type_name(self, t) -> str:
    #     """The nominal/primitive head name of a ResolvedType (wrappers peeled)."""
    #     h = t.head if t.is_wrapper else t
    #     return h.decl.name if h.decl is not None else "?"
    # def _snapshot_emit_value(self, lines, name, tref, cpp_expr, ci, pad, depth, path):
    #     """Render one SNAPSHOT binding (A.2 recursive). `ci` = C++ indent of the
    #     emitted lines; `pad` = leading whitespace printed before `name`; `path` =
    #     class type names already being expanded on this branch (cycle guard).
    #     Every handle deref is guarded so an EMPTY value prints `(empty)`."""
    #     if tref is None:
    #         lines.append(f'{ci}std::cerr << "{pad}{name}@?\\n";')
    #         return
    #     if tref.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
    #         # Raw value-array (`T[]`) — show the @-form; never touch elements.
    #         elem = self._snapshot_type_name(tref.inner)
    #         lines.append(f'{ci}std::cerr << "{pad}{name}@{elem}[]\\n";')
    #         return
    #     tname = self._snapshot_type_name(tref)
    #     if tref.kind is TypeKind.PRIMITIVE and tname != "opaque":
    #         lines.append(f'{ci}std::cerr << "{pad}{tname} {name} = "; '
    #                      f"ENVZN::_ev_snapshot_render(std::cerr, {cpp_expr}); "
    #                      f'std::cerr << "\\n";')
    #         return
    #     if tname in self._SNAPSHOT_TEXT_TYPES:
    #         lines.append(f'{ci}std::cerr << "{pad}{tname} {name} = \\""; '
    #                      f"ENVZN::_ev_snapshot_render(std::cerr, {cpp_expr}); "
    #                      f'std::cerr << "\\"\\n";')
    #         return
    #     # Class-handle types below. Build the element-type param suffix.
    #     ps = tref.args or ()
    #     pstr = ("[" + ",".join(self._snapshot_type_name(p) for p in ps) + "]") if ps else ""
    #     if tname in self._SNAPSHOT_SEQ_TYPES or tname in self._SNAPSHOT_MAP_TYPES:
    #         unit = "pairs" if tname in self._SNAPSHOT_MAP_TYPES else "items"
    #         header = f"{pad}{name}@{tname}{pstr}"
    #         lines.append(f'{ci}ENVZN::_ev_snapshot_coll(std::cerr, "{header}", '
    #                      f'{cpp_expr}, "{unit}");')
    #         return
    #     cd = self._root_class_index.get(tname)
    #     if cd is not None and depth < self._SNAPSHOT_MAX_DEPTH and tname not in path:
    #         child_path = path | {tname}
    #         inner_ci = ci + "    "
    #         lines.append(ci + "if (" + cpp_expr + ") {")
    #         lines.append(inner_ci + 'std::cerr << "' + pad + name + "@" + tname + ' {\\n";')
    #         for f in cd.fields:
    #             ftype = getattr(f, "type", None)
    #             if ftype is None or self._snapshot_type_name(ftype) == "__foreign__":
    #                 continue
    #             # Skip REFERENCE fields — raw pointers that may be expired.
    #             if f.ref_shape is not RefShape.NONE or ftype.kind is TypeKind.REFERENCE:
    #                 continue
    #             fcpp = nm.cxx_spelling(f)
    #             self._snapshot_emit_value(
    #                 lines, f.name, ftype, f"{cpp_expr}->{fcpp}",
    #                 inner_ci, pad + "  ", depth + 1, child_path)
    #         lines.append(inner_ci + 'std::cerr << "' + pad + '}\\n";')
    #         lines.append(ci + "} else {")
    #         lines.append(inner_ci + 'std::cerr << "' + pad + name + "@" + tname + ' (empty)\\n";')
    #         lines.append(ci + "}")
    #         return
    #     # Unknown class (dep/kernel), max depth, or cycle — A.1 handle form.
    #     lines.append(f'{ci}std::cerr << "{pad}{name}@{tname}\\n";')
    def _s_IrSnapshot(self, s, indent):
        """§28.7 SNAPSHOT → the node's `dump` (header line, then every in-scope
        binding, as build_ir lowered them), in its own block. Nothing unless
        `-debug`, so a default build stays byte-identical."""
        if not self._debug_stmts_active():
            return ""
        pad_i = " " * indent
        body = self._emit_body(s.dump, indent + 4)
        return f"{pad_i}{{  // SNAPSHOT (§28.7)" + (f"\n{body}" if body else "") + f"\n{pad_i}}}"

    def _emit_failure_dump(self, s, indent) -> str:
        """#4: the scope + STACKTRACE an ASSERT / ASSERT! / UNREACHABLE! prints just
        before it aborts — the node's `dump`, under `-debug` only (it fires in
        `-prod -debug` too). Ends in a newline when non-empty, as the callers splice
        it between lines."""
        if not self._debug_stmts_active():
            return ""
        body = self._emit_body(s.dump, indent)
        return body + "\n" if body else ""

    def _s_IrStacktrace(self, s, indent):
        """§28.7 STACKTRACE → the node's `dump` (the lexical LABEL chain when inside
        one, then the shadow stack). Nothing unless `-debug`."""
        if not self._debug_stmts_active():
            return ""
        return self._emit_body(s.dump, indent)

    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # def _s_IrSnapshot(self, s, indent):
    #     """§28.7 SNAPSHOT → dump every in-scope variable to std::cerr (bindings
    #     captured by build_ir._capture_scope, ordered locals → params → SELF.*).
    #     No-op unless `-debug` (and not `-prod`), so default / `-prod` builds stay
    #     byte-identical. Port of emit/emitter.py:_emit_stmt_SnapshotStmt (6494)."""
    #     if not self._debug_stmts_active():
    #         return ""
    #     pad_i = " " * indent
    #     inner = " " * (indent + 4)
    #     src = self.ir.target.source_file or "<source>"
    #     _chain = self._label_chain_text()
    #     _in = f" in LABEL {_chain}" if _chain else ""
    #     lines = [f"{pad_i}{{  // SNAPSHOT (§28.7)",
    #              f'{inner}std::cerr << "SNAPSHOT at {src}:{s.span.line}{_in}\\n";']
    #     renames = self._active_field_renames()
    #     for b in s.bindings:
    #         if b.kind == "self":
    #             disp = f"SELF.{b.name}"
    #             cpp = self._this_member(renames.get(b.name) or b.name)
    #         else:
    #             disp = b.name
    #             cpp = b.name
    #         self._snapshot_emit_value(lines, disp, b.type, cpp, inner, "  ", 0, frozenset())
    #     lines.append(f"{inner}std::cerr << std::flush;")
    #     lines.append(f"{pad_i}}}")
    #     return "\n".join(lines)
    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # def _emit_failure_dump(self, bindings, indent) -> str:
    #     """#4: the auto SNAPSHOT + STACKTRACE emitted at an assertion-failure
    #     site (ASSERT / ASSERT! / UNREACHABLE!) just before abort. Active only
    #     when instrumentation (`-debug`) is on — per the build-mode two-axis
    #     model it fires in `-prod -debug` (observable release) too, and emits
    #     nothing in a default or plain `-prod` build (so golden is unaffected).
    #     Reuses the §28.7 scope renderer (`_snapshot_emit_value`)."""
    #     if not self._debug_stmts_active():
    #         return ""
    #     inner = " " * indent
    #     lines = [f'{inner}std::cerr << "  --- scope at failure ---\\n";']
    #     # cross-mixin self-call (resolved on the composed IrEmitter); mypy can't
    #     # see across the mixin composition, same as _s_IrSnapshot's call below.
    #     renames = self._active_field_renames()  # type: ignore[attr-defined]
    #     for b in bindings:
    #         if b.kind == "self":
    #             disp = f"SELF.{b.name}"
    #             cpp = self._this_member(renames.get(b.name) or b.name)
    #         else:
    #             disp = b.name
    #             cpp = b.name
    #         self._snapshot_emit_value(lines, disp, b.type, cpp, inner, "  ", 0, frozenset())
    #     lines.append(f"{inner}ENVZN::_ev_stacktrace_print(std::cerr);")
    #     return "\n".join(lines) + "\n"
    # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
    # def _s_IrStacktrace(self, s, indent):
    #     """§28.7 STACKTRACE → print the `-debug` shadow stack (innermost first)
    #     to std::cerr. No-op unless `-debug` (and not `-prod`); the per-method
    #     `_ev_frame_guard`s that feed the shadow stack are likewise `-debug`-only
    #     (see emit_method), so default / `-prod` stay byte-identical. Faithful
    #     port of emit/emitter.py:_emit_stmt_StacktraceStmt (6538)."""
    #     if not self._debug_stmts_active():
    #         return ""
    #     # P5b: the label chain precedes the call chain. The shadow stack is
    #     # DYNAMIC (who called whom); the label chain is LEXICAL (where in the
    #     # method this statement sits), so they answer different questions and
    #     # both are worth printing.
    #     _chain = self._label_chain_text()
    #     if _chain:
    #         return (f'{" " * indent}std::cerr << "LABEL {_chain}\\n";\n'
    #                 f"{' ' * indent}ENVZN::_ev_stacktrace_print(std::cerr);")
    #     return f"{' ' * indent}ENVZN::_ev_stacktrace_print(std::cerr);"
