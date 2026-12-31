# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_bind_diagnostics.py — FOREIGN BIND validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_bind_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Analyzer-side checks on `FOREIGN BIND` declarations
#   (Constitution I.N.h, FOREIGN BIND). Enforces the
#   boundary-type catalogue at every param / return position, the
#   ByteBuffer-as-parameter-only restriction, the owned-return marker
#   constraint, the SETS_ERRNO needs-a-value-slot rule, the CONSTANT-
#   must-be-integer-primitive rule, and the cross-file conflicting-
#   redeclaration check. Legacy bodyless `FOREIGN` declarations keep the
#   older `Foreign_Parameters` rule and are checked in
#   analyze/cross_module_diagnostics._validate_all_foreigns.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes raised — E1143, E2090, E2091, E2092, E2093, E2094, E2095, E2096,
#   E2097, E2101, E2143, E2154, E2159, E2160, E2174, E2184, the C-catalog
#   findings E2161–E2167, and the warning W2146. The boundary-type
#   predicate `_is_boundary_type` knows
#   the four classes that legitimately cross a C boundary: the scalar
#   set (`_SCALAR_BOUNDARY` — int/float/boolean/byte primitives plus
#   String); ByteBuffer as parameter only; the `opaque` primitive and
#   per-file `OPAQUE` type binds; UNSAFE-adjective primitives
#   (UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR lower to a raw
#   void*-backed wrapper); and Envzn STRUCTs whose every field is
#   transitively boundary-legal (E2096 fires when a field isn't).
#
#   The LOAD parameter modifier (I.N.h.i) admits a single
#   write-through DynamicByteBuffer parameter. The parser rejects LOAD
#   outside a FOREIGN BIND parameter slot (E2100); this analyzer
#   rejects LOAD on any non-DynamicByteBuffer type (E2101); the emitter
#   rejects a non-named-variable call-site argument bound to a LOAD
#   parameter (E2102).
#
#   `_classify_fail` selects the diagnostic code by position and type:
#   STRUCT → E2096, ByteBuffer return → E2092, otherwise E2090 (param)
#   or E2091 (return). The owned-return `$*` / `$(freer)` marker is
#   String-only (E2093); SETS_ERRNO requires a non-void value slot
#   (E2094). FOREIGN BIND CONSTANTs must be int-typed (E2095).
#
#   The redeclaration check (`validate_foreign_bind_redeclarations`)
#   builds a `name → signature` map across every BIND in the program;
#   a redeclaration with a different signature fires E2097. Diagnostics
#   route through `ces._ces.report_fatal` when CES is live; pass-unit
#   tests catch the ValueError raised by `_report`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _INT_TYPES                       — int primitives for E2095
#       _SCALAR_BOUNDARY                 — scalar boundary-legal primitives
#
#   ─ Diagnostic helpers
#       _report(code, src, line, col)    — CES-routed fatal (raises VE)
#       _check_c_abi_placement, _foreign_type_names, _returns_col, _returns_node
#
#   ─ Boundary-type machinery
#       _is_boundary_type(t, position, module_structs, opaque_names, _visiting)
#       _classify_fail(t, position, module_structs, opaque_names)
#       _type_key(t)                     — hashable redecl signature key
#       _bind_params, _is_own_element, _owned_return_shape
#
#   ─ Public entries
#       validate_foreign_bind_decls(program, path, module_structs)
#                                          — per-file E2090–E2096 checks
#       validate_foreign_bind_redeclarations(programs, ev_paths)
#                                          — cross-file E2097 check
#       check_against_c_catalog(programs, ev_paths, manifest)
#                                          — E2161–E2167 against the C catalog
#       validate_element_facts_kernel_only(program, module_name, src)
#                                          — E2174
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.foreign_bind_diagnostics — analyzer checks for the
`FOREIGN BIND` family (Constitution I.N.h).

Enforces, on `FOREIGN BIND` declarations only (legacy bodyless `FOREIGN`
keeps the older `Foreign_Parameters` rule, checked in
analyze/cross_module_diagnostics._validate_all_foreigns):

  E2090  param type cannot cross the C boundary
  E2091  return type cannot cross the C boundary
  E2092  `RETURNS ByteBuffer` — ByteBuffer is parameter-only
  E2093  `$*` / `$(freer)` owned-return marker on a return that is not a String,
         a String[] or a Dictionary[String, String, H]
  E2094  `SETS_ERRNO` on a void-return binding
  E2095  `FOREIGN BIND CONSTANT` type is not an integer primitive
  E2096  an Envzn STRUCT crossing the boundary has a non-boundary field
  E2097  conflicting `FOREIGN BIND` redeclaration across files
  E2101  LOAD parameter modifier on an ineligible type (V1: DynamicByteBuffer only)
  E2154  a 1-D native array parameter C has no way to find the end of
  E2184  a struct returned by value: an Envzn STRUCT, or a FOREIGN_TYPE aggregate (I.N(h.x))

Also E1143 (a moded return or parameter), E2143 (a C-ABI type outside FOREIGN),
E2159 / E2160 (a `count` return), E2161–E2167 (C-catalog findings), E2174 (an
ELEMENT fact outside the kernel) and the warning W2146 (a 64-bit LOAD out-param).

Called from `cross_module_diagnostics._validate_all_foreigns`, which supplies the
per-file paths and the module-wide STRUCT map.
"""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.common import c_catalog
from compiler.common import foreign_bounds
from compiler.common import primitives


# Integer primitives — the only types a FOREIGN BIND CONSTANT may bind.
# Derived from the primitive registry, never a hand-written list: a list goes
# stale when a primitive is added (`int128`/`uint128` were missed that way), and
# `_SCALAR_BOUNDARY` below builds on this set, so a gap would propagate there too.
_INT_TYPES: frozenset = primitives.names_of_kind(*primitives.INT_KINDS)
# Scalar primitives that cross a FOREIGN BIND boundary directly.
# `binary` is here: an octet is exactly as boundary-legal as the `uint8` it
# shares a representation with, and `binary[]` is admitted as an ARRAY element
# (`_VA_BOUNDARY_ELEMS` below), so the SCALAR spelling must be too — otherwise
# `FOREIGN BIND f(binary v)` is rejected while `FOREIGN BIND f(binary[] v)`
# passes.
_SCALAR_BOUNDARY = _INT_TYPES | frozenset({"float32", "float64", "boolean", "binary"})

# the C-ABI boundary types (`C.size_t`, `C.ssize_t`, `C.long`,
# `C.unsignedLong`, `C.mode_t`). Kept SEPARATE from `_SCALAR_BOUNDARY` deliberately:
# `_VA_BOUNDARY_ELEMS` is derived by subtracting from that set, so folding
# these in would silently admit `C.size_t[]` as a value-array element and take
# on the `call_args.py:_FFI_BUFFER_ELEMS` keep-in-sync obligation for a form
# nothing needs yet. Derived from primitives.py's `c_abi` kind.
_C_ABI_BOUNDARY = frozenset(p.name for p in primitives.all_active() if p.kind == "c_abi")


def _check_c_abi_placement(program, path) -> None:
    """Does:    rejects a C-ABI type (`C.size_t` &c.) in an ordinary signature: it is admissible
             ONLY inside a FOREIGN / FOREIGN BIND declaration.
    When:    validate_foreign_bind_decls, first, for every file.
    Expects: program: one file's parsed Program. path: its path.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no ordinary signature names a C-ABI type.
    Errors:  E2143 at the first such parameter or return type, through _report; fatal.

    Only method params and returns need checking: a local declaration is a parse error and a class
    field is E1008, but a method signature accepted one SILENTLY, putting a
    platform-variable width into ordinary Envzn code, which I.D.x forbids. Every ordinary signature
    is read: METHODs, INITs, CONVERSIONS operators and INTERFACE methods. This read `cls.inits`,
    which no ClassDecl has, so no INIT, operator or interface signature was ever checked.
    """
    src = str(path)
    # Every ordinary signature: a class's METHODs, INITs and CONVERSIONS
    # operators, and every INTERFACE signature. This read `cls.inits`, which no
    # ClassDecl has (it is `init` + `extra_inits`), so no INIT was ever checked,
    # nor any operator or interface signature.
    from compiler.analyze.control_flow_scope import owner_params
    from compiler.analyze.support import _all_inits

    hosts: list = []
    for cls in getattr(program, "classes", []) or []:
        hosts += list(getattr(cls, "methods", []) or [])
        hosts += _all_inits(cls)
        hosts += list(getattr(cls, "operators", []) or [])
    for iface in getattr(program, "interfaces", []) or []:
        hosts += list(getattr(iface, "methods", []) or [])
    for m in hosts:
        line = getattr(m, "line", 0) or 0
        for prm in owner_params(m):
            t = getattr(prm, "type", None)
            if t is not None and getattr(t, "name", None) in _C_ABI_BOUNDARY:
                _report(2143, src, line, getattr(prm, "col", 0) or 0, at=prm)
        rt = getattr(m, "return_type", None)
        if rt is not None and getattr(rt, "name", None) in _C_ABI_BOUNDARY:
            _report(2143, src, line, getattr(rt, "col", 0) or 0, at=rt)


def _foreign_type_names(program) -> set:
    """Does:    names the FOREIGN_TYPE BIND handles a file declares (each a pointer return).
    When:    validate_foreign_bind_decls, judging `SETS_ERRNO(EMPTY)`.
    Expects: program: one file's parsed Program.
    Returns: the set of handle names; empty when none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {tb.name for tb in getattr(program, "foreign_type_binds", []) or []}


def _returns_col(fd) -> int:
    """Does:    finds the column of a binding's RETURNS list, for the codes that judge its SHAPE.
    When:    validate_foreign_bind_decls, for E2094.
    Expects: fd: a FOREIGN BIND declaration.
    Returns: the return type's column; the binding's own column when it returns void; 0 when neither
             has one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    E2094 is a verdict on what the binding returns, so the caret belongs on the return type rather
    than on the `FOREIGN` keyword thirty characters to its left. The void arm falls back to the
    declaration, which is the right answer there: the fault IS the absence.
    """
    rt = getattr(fd, "return_type", None)
    return (getattr(rt, "col", 0) or 0) if rt is not None else (getattr(fd, "col", 0) or 0)


def _returns_node(fd):
    """Does:    picks the node _returns_col measures.
    When:    validate_foreign_bind_decls, for E2094's span.
    Expects: fd: a FOREIGN BIND declaration.
    Returns: the return type, else the binding.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    rt = getattr(fd, "return_type", None)
    return rt if rt is not None else fd


def _report(
    code: int, src: str, line: int, col: int = 0, at=None, detail: str = "", fix=None
) -> None:
    """Does:    reports a FOREIGN BIND diagnostic at a line and column.
    When:    every check in this file but E1143 and the C catalog's.
    Expects: code: the error number. src: the file. line, col: the location; col defaults to 0 for a
             caller with genuinely no node. at: the node to span, or None. detail, fix: an
             optional detail line and fix-it.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns: the violation ends the per-file walk, matching legacy FOREIGN
             validation, which also raises on the first offending declaration.
    Errors:  E<code> through CES, fatal, so the build fails; with no CES engine, a ValueError naming
             the code.

    THE COLUMN IS A PARAMETER, not a hardcoded 0. Every FOREIGN code in this file
    reported `file:LINE:0` — no column and so no caret — because this one helper passed a literal
    zero for all of them. Each caller has the offending node in scope and can say exactly WHICH part
    of the declaration is wrong.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, col, at=at, detail=detail or None, fix=fix)
    raise ValueError(f"line {line}: FOREIGN BIND boundary violation — see E{code}.")


def _boundary_report(code: int, src: str, line: int, col: int, at, t) -> None:
    """Does:    reports a boundary refusal (E2090 / E2091 / …) for a parameter or return type,
             naming the C type's FOREIGN BIND spelling when the developer wrote a C/C++ name.
    When:    validate_foreign_binds, for a parameter or return type _classify_fail refused.
    Expects: code: the error number. src, line, col: the location. at: the node to span. t: the
             refused TypeRef.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns, as _report.
    Errors:  E<code> through _report, with a detail and fix-it when t is a C/C++ spelling
             (`size_t` → `C.size_t`, `bool` → `boolean`).
    """
    from compiler.analyze.undefined_type_diagnostics import foreign_spelling_hint

    detail, fix = foreign_spelling_hint(t, at_bind=True) or ("", None)
    _report(code, src, line, col, at=at, detail=detail, fix=fix)


def _is_boundary_type(
    t,
    position: str,
    module_structs: dict,
    opaque_names: frozenset,
    _visiting=None,
    enum_names: frozenset = frozenset(),
) -> bool:
    """Does:    tests whether a TypeRef may cross a FOREIGN BIND boundary at a position (I.N.h).
    When:    _classify_fail; recursively for a crossed STRUCT's fields.
    Expects: t: a TypeRef, or None. position: "param", "return" or "field". module_structs: the
             module-wide {name: StructDecl}. opaque_names: the FOREIGN_TYPE handle names. _visiting:
             the STRUCTs already being expanded. enum_names: the module's enums.
    Returns: True for void or None; a value or N-D array of a blittable scalar at param
             (`float64[,]` matrices; never `boolean[]`); `String[]` at param or return; an
             UNSAFE primitive anywhere; a C-ABI type at param or return; a scalar primitive or
             String; ByteBuffer at param; an ENUM at param (as its int32);
             `opaque` or a handle; `Dictionary[String, String, H]` at param or return; a STRUCT
             whose every field crosses as a field. False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The N-D array guard MUST precede the scalar-name check: an ND array's `t.name` is its element,
    so it would be accepted as a bare scalar and mis-emitted. The value-array element set is kept in
    sync with cxx_emit/emitter/call_args.py _FFI_BUFFER_ELEMS.
    """
    if t is None or t.name == "void":
        return True  # void return
    # Value-array (and ND-array, below) of a blittable scalar primitive:
    # admit at parameter position. The C ABI lowering passes a `T*` (via
    # `.data()` or `.mutable_data()` when LOAD is set); any length/dim/stride
    # is passed as an explicit companion param (the caller writes it — the
    # compiler does not synthesize it). The element set is the char/byte family
    # plus every fixed-width numeric primitive (ints + float32/float64) — the
    # blittable-scalar-buffer types that have a C-ABI pointer meaning; `boolean`
    # is excluded: `boolean[]` is legal Envzn (I.J(k)), but
    # handing one to C as `_Bool*` is not yet decided. This is the BLAS/LAPACK enablement
    # (`double*`/`int*` operands, `float64[,]` matrices). Returns of
    # value/ND arrays stay rejected — see the E2092 structural reason.
    # KEEP IN SYNC with cxx_emit/emitter/call_args.py _FFI_BUFFER_ELEMS.
    _VA_BOUNDARY_ELEMS = frozenset(
        {
            "char8",
            "char16",
            "char32",
            "binary",
        }
    ) | (_SCALAR_BOUNDARY - frozenset({"boolean"}))
    if (getattr(t, "is_array", False) or t.fixed_dims) and position == "param":
        if t.name in _VA_BOUNDARY_ELEMS:
            return True
    if getattr(t, "is_array", False):
        # A `String[]` crosses
        # as a NULL-terminated `const char**` at param + return — the array-at-
        # the-boundary form. Other element arrays (besides the
        # char-family value-arrays admitted at param above) still never cross.
        if t.name == "String" and position in ("param", "return"):
            return True
        return False  # other arrays never cross
    if getattr(t, "is_ndarray", False):
        # A dense N-D array (`float64[,]` / `[m,n]` / `[3,4]`) crosses at PARAM
        # position as its raw contiguous column-major buffer pointer (`.data()` /
        # `.mutable_data()`) — the same blittable-scalar element set as value-
        # arrays (LAPACK/BLAS matrix operands, no boundary transpose).
        # This guard MUST precede the scalar-name check below: an ND array's
        # `t.name` is its element (e.g. "float64"), so without it the array would
        # be wrongly accepted as a bare scalar and then mis-emitted. Never crosses
        # at return/field (same structural reason as value-arrays).
        return position == "param" and t.name in _VA_BOUNDARY_ELEMS
    # UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR cross the FFI boundary as
    # `_UnsafeHandle<T>` (a struct holding a raw void*). All UNSAFE primitive
    # names are boundary-legal at any position (param / return / field) since
    # the wrapper is ABI-equivalent to a pointer.
    if "UNSAFE" in getattr(t, "runtime_adjectives", []):
        return True
    name = template_uses.head(t)  # M2: a Dictionary instance is a Dictionary
    # C-ABI boundary types cross at param and return, NEVER at field. They
    # exist only to name a C type at the boundary; a crossed STRUCT holding one
    # would put a platform-variable width into Envzn storage, which is exactly
    # what the not-storable rule forbids.
    if name in _C_ABI_BOUNDARY:
        return position in ("param", "return")
    if name in _SCALAR_BOUNDARY or name == "String":
        return True
    if name == "ByteBuffer":
        return position == "param"  # parameter-only
    # An ENUM crosses as its int32 value, at PARAMETER position
    # only: C cannot be trusted to hand back one of the enum's cases, and an
    # out-of-range value would break MATCH's exhaustiveness.
    if name in enum_names and not getattr(t, "is_array", False):
        return position == "param"
    if name == "opaque" or name in opaque_names:
        return True
    if name == "Dictionary" and position in ("param", "return"):
        # A `Dictionary[String, String, H]` crosses as a NULL-terminated
        # `const char**` of alternating key,value,...,NULL entries. Restricted to
        # String keys + values (the char** convention); the hasher type-arg is
        # immaterial at the boundary.
        params = template_uses.type_args(t)  # M3
        return (
            len(params) >= 2
            and getattr(params[0], "name", None) == "String"
            and getattr(params[1], "name", None) == "String"
        )
    if name in module_structs:
        # An Envzn STRUCT crosses when every field is transitively a
        # boundary type. C library structs have no Envzn name and so
        # never reach here.
        visiting = _visiting or set()
        if name in visiting:
            return True  # self-referential guard
        visiting = visiting | {name}
        return all(
            _is_boundary_type(f.type, "field", module_structs, opaque_names, visiting)
            for f in module_structs[name].fields
        )
    return False


def _struct_by_value(t, struct_names) -> bool:
    """Does:    tests whether a FOREIGN BIND result slot is a struct held by value (I.N(h.x)).
    When:    validate_foreign_bind_decls (an Envzn STRUCT) and check_against_c_catalog (a
             FOREIGN_TYPE the catalog finds is an aggregate), for E2184.
    Expects: t: a return slot's TypeRef, or None. struct_names: the names to refuse.
    Returns: True when t names one of them bare: not an array, a fixed array or an N-D array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and t.name in struct_names
        and not getattr(t, "is_array", False)
        and not t.fixed_dims
        and not getattr(t, "is_ndarray", False)
    )


def _refuse_struct_returns(fd, struct_names, src: str) -> None:
    """Does:    refuses a binding whose return, or a pipe return's success value, is a struct by
             value: E2184 (I.N(h.x)). How C returns one is each platform's calling convention, so
             the result comes back through an out-parameter instead.
    When:    validate_foreign_bind_decls and check_against_c_catalog, for each FOREIGN BIND.
    Expects: fd: a FOREIGN BIND declaration. struct_names: the struct names to refuse. src: the file.
    Returns: nothing when no slot is one.
    Mutates: nothing.
    Fails:   never returns on a refusal.
    Errors:  E2184, fatal, at the slot's type.
    """
    slots = [(fd.return_type, fd.return_type)] + [(er.type, er) for er in fd.extra_returns]
    for t, node in slots:
        if not _is_own_element(fd, t) and _struct_by_value(t, struct_names):
            _report(
                2184,
                src,
                getattr(t, "line", 0) or getattr(fd, "line", 0),
                getattr(t, "col", 0) or getattr(node, "col", 0) or 0,
                at=node,
            )


def _classify_fail(
    t,
    position: str,
    module_structs: dict,
    opaque_names: frozenset,
    enum_names: frozenset = frozenset(),
) -> int | None:
    """Does:    picks the diagnostic code for a type that cannot cross at a position.
    When:    validate_foreign_bind_decls, for each parameter, return and extra return.
    Expects: t: a TypeRef, or None. position: "param" or "return". module_structs, opaque_names,
             enum_names: as for _is_boundary_type.
    Returns: None when the type crosses; else 2096 for a STRUCT with a bad field, 2092 for a
             ByteBuffer return, 2090 at param, 2091 at return.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if _is_boundary_type(t, position, module_structs, opaque_names, enum_names=enum_names):
        return None
    if t is not None and t.name in module_structs:
        return 2096  # STRUCT, bad field
    if t is not None and t.name == "ByteBuffer" and position == "return":
        return 2092  # ByteBuffer return
    return 2090 if position == "param" else 2091


def _bind_params(params) -> list[foreign_bounds.BindParam]:
    """Does:    reduces one FOREIGN BIND's AST parameters to what the bounds rule reads:
             name, type name, shape and LOAD.
    When:    validate_foreign_bind_decls (E2154, the `count` return); _catalog_sig.
    Expects: params: the binding's parameters.
    Returns: a list of foreign_bounds.BindParam. `T[]`, `T[N]` and `T[N+]` are the 1-D native arrays
             (ARRAY); an N-D array or a chained `T[2][3]` is OTHER_ARRAY; anything else is SCALAR.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for p in params:
        t = p.type
        if t is None:
            shape = foreign_bounds.Shape.SCALAR
        elif getattr(t, "is_ndarray", False) or len(t.fixed_dims) > 1:
            shape = foreign_bounds.Shape.OTHER_ARRAY
        elif getattr(t, "is_array", False) or t.fixed_dims:
            shape = foreign_bounds.Shape.ARRAY
        else:
            shape = foreign_bounds.Shape.SCALAR
        out.append(
            foreign_bounds.BindParam(
                p.name, getattr(t, "name", None), shape, bool(getattr(p, "is_load", False))
            )
        )
    return out


def _is_own_element(fd, t) -> bool:
    """Does:    tests whether a type is the generic bind's own type parameter as one element, not an
             array.
    When:    validate_foreign_bind_decls, for a plain `T v` parameter and a `RETURNS T`.
    Expects: fd: a FOREIGN BIND declaration. t: a TypeRef, or None.
    Returns: True for a bare type parameter; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and t.name in (getattr(fd, "type_params", None) or ())
        and not getattr(t, "is_array", False)
        and not t.fixed_dims
        and not getattr(t, "is_ndarray", False)
    )


def _type_key(t) -> tuple | None:
    """Does:    builds a hashable signature key for a TypeRef, for the conflicting-redeclaration
             compare.
    When:    validate_foreign_bind_redeclarations.
    Expects: t: a TypeRef, or None.
    Returns: (name, is_array, is_ndarray, nd_rank); None for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return None
    return (
        t.name,
        bool(getattr(t, "is_array", False)),
        bool(getattr(t, "is_ndarray", False)),
        int(getattr(t, "nd_rank", 0)),
    )


def validate_foreign_bind_decls(
    program,
    path,
    module_structs: dict,
    kernel_structs: "frozenset[str]" = frozenset(),
    enum_names: "frozenset[str]" = frozenset(),
) -> None:
    """Does:    runs the per-file FOREIGN BIND checks on one parsed file's FOREIGN BIND declarations
             and FOREIGN BIND CONSTANTs.
    When:    cross_module_diagnostics._validate_all_foreigns, once per file; the
             tests/test_foreign_bind_analysis.py family.
    Expects: program: one file's parsed Program. path: its path. module_structs: the module-wide
             {name: StructDecl} map (STRUCTs may live in structs.ev). kernel_structs: the kernel's
             STRUCT names. enum_names: the module's enum names.
    Returns: nothing.
    Mutates: each binding that passes every check: `boundary_checked` is set True, which
             foreign_proofs reads (this runs before the verdict ledger opens).
    Fails:   skips legacy bodyless FOREIGN declarations, which keep the older rule.
    Errors:  E2143 first, through _check_c_abi_placement. Per binding: E1143 for a moded return or
             parameter that is not the bind's own T or a STRUCT; E2101 for LOAD on an ineligible
             type; E2090, E2091, E2092 and E2096 for a type that cannot cross; E2154 for a 1-D array
             C cannot find the end of; E2159 and E2160 for a `count` return that names two
             LOAD arrays or is not an integer; E2093 for an owned-return marker on the wrong shape;
             E2094 for a SETS_ERRNO / pipe mismatch. E2095 for a CONSTANT that is not an integer.
             All fatal. W2146, a warning, at a 64-bit LOAD out-param.

    A PIPE IS SPELLED, NEVER INFERRED: SETS_ERRNO and a `RETURNS (T | STATUS)`
    pipe require each other, and the pipe's STATUS arm is never judged as crossing the boundary.
    `SETS_ERRNO(EMPTY)` needs a pointer return.
    """
    src = str(path)
    # E2143: C-ABI types are FOREIGN-only. Checked FIRST and for every
    # file — a module with no FOREIGN decls at all can still name `C.size_t`
    # in an ordinary method signature.
    _check_c_abi_placement(program, path)
    # A FOREIGN_TYPE handle — opaque (`void*`) or typed (`<cpp> *`) — is a
    # pointer and crosses the boundary at any position. `typed_handle_names`
    # are additionally admissible as a `LOAD <handle>` write-through
    # out-param (C `<cpp> **`, the emitter passes `&res`).
    _binds = getattr(program, "foreign_type_binds", [])
    typed_handle_names = frozenset(tb.name for tb in _binds if tb.kind == "concrete")
    opaque_names = frozenset(tb.name for tb in _binds)  # opaque ∪ typed

    for fd in program.foreigns:
        if not getattr(fd, "is_bind", False):
            continue  # legacy FOREIGN — old rule
        line = getattr(fd, "line", 0)

        if getattr(fd, "returns_is_reference", False) or getattr(
            fd, "returns_is_mutable_reference", False
        ):
            # `RETURNS [MUTABLE] REFERENCE T` is a generic bind's own `T` only: C hands
            # back the address of a T it owns. Any other type has no Envzn
            # owner for the borrow to point into.
            rt = fd.return_type
            if (
                rt is None
                or rt.name not in (getattr(fd, "type_params", None) or ())
                or getattr(rt, "is_array", False)
                or rt.fixed_dims
            ):
                if ces._ces:
                    ces._ces.report_fatal(
                        1143,
                        src,
                        getattr(rt, "line", 0) or line,
                        getattr(rt, "col", 0) or 0,
                        situation="on_foreign",
                        at=rt or fd,
                    )
                raise ValueError(
                    f"line {line}: a FOREIGN return is a value unless it is "
                    f"the bind's own T — see E1143."
                )

        for param in fd.params:
            # A FOREIGN parameter takes no mode, except a STRUCT:
            # `REFERENCE S` / `MUTABLE REFERENCE S` cross as
            # `const S *` / `S *`. Any other moded parameter is still E1143.
            if getattr(param, "is_reference", False) or getattr(
                param, "is_mutable_reference", False
            ):
                t = param.type
                # A generic bind's own `T` by REFERENCE (`ev_ndarr_fill[T](…, REFERENCE T v,
                # ELEMENT OF T)`): the element's address, `const void *`.
                if (
                    t is not None
                    and t.name in (getattr(fd, "type_params", None) or ())
                    and not getattr(t, "is_array", False)
                    and not t.fixed_dims
                ):
                    continue
                if (
                    t is None
                    or (t.name not in module_structs and t.name not in kernel_structs)
                    or getattr(t, "is_array", False)
                    or t.fixed_dims
                    or getattr(t, "is_ndarray", False)
                ):
                    if ces._ces:
                        ces._ces.report_fatal(
                            1143,
                            src,
                            getattr(param, "line", 0) or line,
                            getattr(param, "col", 0) or 0,
                            situation="on_foreign",
                            at=param,
                        )
                    raise ValueError(
                        f"line {line}: a FOREIGN parameter takes no mode "
                        f"unless it is a STRUCT — see E1143."
                    )
                if t.name not in module_structs:
                    continue  # a kernel STRUCT: the kernel's C struct (`EvArr`), its
                    # fields judged where the kernel declares it (6a′)
            if getattr(param, "is_load", False):
                # LOAD admits only value-array forms (`T[]`, `T[N]`,
                # `T[N+]`). The parser already gated LOAD to FOREIGN
                # BIND parameter slots (E2100); here we enforce the
                # type restriction (E2101). A value-array carries the
                # storage that the C side writes through — the emitter
                # lowers a LOAD value-array arg via the hidden
                # `mutable_data()` accessor on the C++ container.
                t = param.type
                is_value_array = t is not None and (
                    t.is_array or bool(t.fixed_dims) or getattr(t, "is_ndarray", False)
                )
                # A typed FOREIGN_TYPE handle is also LOAD-admissible: the
                # write-through out-param case (`LOAD AddrInfo res` →
                # `struct addrinfo ** res`, emitter passes `&res`).
                is_typed_handle = t is not None and t.name in typed_handle_names
                # a C-ABI SCALAR is the third LOAD-admissible form — the
                # in/out scalar out-param (`LOAD C.size_t siglen` →
                # `size_t *`). This is the only way to express a pointer to a
                # C typedef whose identity differs from every fixed-width
                # primitive (`size_t` is `unsigned long`, `uint64_t` is
                # `unsigned long long` on Darwin — and they swap on Linux).
                # Array-shaped C.* is deliberately NOT admitted here; nothing
                # needs it yet, and it would drag in the _FFI_BUFFER_ELEMS
                # keep-in-sync obligation.
                is_c_abi_scalar = (
                    t is not None
                    and t.name in _C_ABI_BOUNDARY
                    and not getattr(t, "is_array", False)
                    and not t.fixed_dims
                    and not getattr(t, "is_ndarray", False)
                )
                # A generic bind's own type parameter (`LOAD T out`): C writes one
                # element through its address (`ev_arr_remove[T]`).
                is_element_out = (
                    t is not None
                    and t.name in (getattr(fd, "type_params", None) or ())
                    and not getattr(t, "is_array", False)
                    and not t.fixed_dims
                    and not getattr(t, "is_ndarray", False)
                )
                if not (is_value_array or is_typed_handle or is_c_abi_scalar or is_element_out):
                    _report(2101, src, line, getattr(param, "col", 0) or 0, at=param)
                # W2146: a 64-bit FIXED-WIDTH out-param is a portability
                # trap. The compiler never sees the C prototype (a bind emits
                # no C++ signature — clang type-checks against the module's
                # headers), so this is a SMELL rule, not a mismatch check.
                # `int64`/`uint64` lower to `long long` flavours while C's
                # `size_t`/`long` are `long` flavours — and which one matches
                # FLIPS between macOS and Linux. The 32-bit case is deliberately
                # NOT flagged: `uint32_t` is `unsigned int` everywhere we build.
                if t is not None and getattr(t, "name", None) in ("int64", "uint64") and ces._ces:
                    # At the out-param itself: a bind often carries several.
                    ces._ces.report_warning(
                        2146,
                        src,
                        getattr(param, "line", 0) or line,
                        getattr(param, "col", 0) or 0,
                        at=param,
                    )
                # LOAD bypasses the standard boundary-type predicate;
                # the value-array is the boundary type when LOAD-marked.
                continue
            if _is_own_element(fd, param.type):
                continue  # a plain `T v`: the value's bytes, moved to C
            code = _classify_fail(param.type, "param", module_structs, opaque_names, enum_names)
            if code is not None:
                _boundary_report(code, src, line, getattr(param, "col", 0) or 0, param, param.type)

        # E2154: every 1-D native array must say where it ends — the
        # rule is compiler/common/foreign_bounds.py, shared with the emitter,
        # which lowers the runtime checks for the arrays it does bound.
        for verdict in foreign_bounds.classify(_bind_params(fd.params)):
            if verdict.kind is foreign_bounds.BoundKind.UNBOUNDED:
                param = fd.params[verdict.index]
                _report(
                    2154,
                    src,
                    getattr(param, "line", 0) or line,
                    getattr(param, "col", 0) or 0,
                    at=param,
                )

        rt = fd.return_type
        # A return named `count` is a LOAD array's fill count (I.N (h.iii);
        # translate request load_fill_count): after the call the array's length
        # is that count. It names ONE array, and it must be a number of them.
        # With no LOAD array it is only a name, and nothing is checked.
        if getattr(fd, "return_name", "") == "count":
            loads = [
                bp
                for bp in _bind_params(fd.params)
                if bp.is_load and bp.shape is foreign_bounds.Shape.ARRAY
            ]
            if len(loads) >= 2:
                _report(
                    2159,
                    src,
                    getattr(rt, "line", 0) or line,
                    getattr(rt, "col", 0) or 0,
                    at=rt if rt is not None else fd,
                )
            elif (
                loads
                and rt is not None
                and not foreign_bounds.is_integer_type(getattr(rt, "name", None))
            ):
                _report(
                    2160, src, getattr(rt, "line", 0) or line, getattr(rt, "col", 0) or 0, at=rt
                )
        # An Envzn STRUCT never comes back by value (I.N(h.x)), whatever its fields.
        _refuse_struct_returns(fd, module_structs, src)
        if rt is not None and rt.name != "void" and not _is_own_element(fd, rt):
            # (a generic bind's own `T` returns as a borrow or a trailing out)
            code = _classify_fail(rt, "return", module_structs, opaque_names, enum_names)
            if code is not None:
                _boundary_report(code, src, line, getattr(rt, "col", 0) or 0, rt, rt)
        # THE STATUS ARM OF A DECLARED PIPE NEVER CROSSES THE BOUNDARY, so it is
        # not judged as though it did. `RETURNS (int32 fd | STATUS status)` says
        # the C function returns an `int32`; the `STATUS` is what the emitted
        # errno wrapper adds on this side of the boundary, and asking whether a
        # STATUS is a valid C return type is asking about a value C never sees.
        # Without this the honest declaration was refused as E2091 while the
        # dishonest `RETURNS int32` sailed through — the exact inversion that let
        # the pipe stay hidden.
        # Keyed on the DECLARED shape alone. Pairing it with `sets_errno` too
        # would make a pipe-without-SETS_ERRNO report E2091 ("cannot cross the
        # boundary") — true but useless, because the fault is not the STATUS's
        # type, it is that nothing produces one. That case belongs to E2094
        # below and must reach it.
        _pipe_status_arm = getattr(fd, "return_is_pipe", False)
        for er in fd.extra_returns:
            if _pipe_status_arm and getattr(er.type, "name", None) == "STATUS":
                continue
            code = _classify_fail(er.type, "return", module_structs, opaque_names, enum_names)
            if code is not None:
                _report(
                    code, src, line, getattr(er, "col", 0) or getattr(er.type, "col", 0) or 0, at=er
                )

        # `$*` / `$(freer)` — the three shapes that arrive as C strings the caller
        # can be handed: `String`, and the two NULL-terminated
        # `const char**` forms, `String[]` and `Dictionary[String, String, H]`,
        # where the binding frees every element and then the array.
        if fd.owned_return is not None and not _owned_return_shape(rt):
            _report(2093, src, line, getattr(fd, "col", 0) or 0, at=fd)

        # SETS_ERRNO needs a value slot — a void binding has none.
        if fd.sets_errno_sentinel is not None and (rt is None or rt.name == "void"):
            _report(2094, src, line, _returns_col(fd), at=_returns_node(fd))

        # A PIPE IS SPELLED, NEVER INFERRED. `SETS_ERRNO`
        # makes the binding yield the value XOR a STATUS, so its RETURNS list
        # must SAY so: `RETURNS (int32 fd | STATUS status)`. It used to be
        # written `RETURNS int32` and the pipe appeared only at the call site,
        # which meant nothing in the declaration told a reader that
        # `IF FOREIGN::open(...) THEN { .fd = $RETURNED }` was even legal — and
        # nothing told the COMPILER either: the condition rule read the binding
        # as a bare `int32` in a boolean position. The two halves are one rule
        # with one spelling now.
        elif fd.sets_errno_sentinel is not None and not getattr(fd, "return_is_pipe", False):
            _report(2094, src, line, _returns_col(fd), at=_returns_node(fd))
        # ...and the converse: the STATUS arm has no producer without SETS_ERRNO.
        elif fd.sets_errno_sentinel is None and getattr(fd, "return_is_pipe", False):
            _report(2094, src, line, _returns_col(fd), at=_returns_node(fd))
        # `SETS_ERRNO(EMPTY)` is the NULL of a POINTER return — an `UNSAFE.HANDLE`
        # or a FOREIGN TYPE handle. An integer return has no EMPTY to compare with.
        elif fd.sets_errno_sentinel == "EMPTY" and not (
            rt is not None
            and not getattr(rt, "is_array", False)
            and (
                rt.name in primitives.UNSAFE_PRIMITIVE_TYPES
                or rt.name in _foreign_type_names(program)
            )
        ):
            _report(2094, src, line, _returns_col(fd), at=_returns_node(fd))
        # The positive branch: every check above passed. This
        # runs per file before the verdict ledger opens, so the verdict is recorded
        # on the binding and foreign_proofs reads it.
        fd.boundary_checked = True

    for fc in getattr(program, "foreign_constants", []):
        if fc.type is None or fc.type.name not in _INT_TYPES:
            _report(2095, src, getattr(fc, "line", 0), getattr(fc, "col", 0) or 0, at=fc)


def validate_foreign_bind_redeclarations(programs, ev_paths) -> None:
    """Does:    requires a FOREIGN BIND name, or a FOREIGN BIND CONSTANT, redeclared in another file
             to carry an identical signature.
    When:    cross_module_diagnostics._validate_all_foreigns, once per module.
    Expects: programs: every file's Program. ev_paths: their paths, in the same order.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no name is redeclared differently.
    Errors:  E2097 at the first conflicting redeclaration; fatal, through _report.

    FOREIGN scope is per file (I.N.h), so two files may each bind the same C symbol; the module
    emits ONE definition, and this check makes that definition honest — the emitter never chooses
    between two shapes. The CONSTANT half matters as much: without it, a constant re-bound at a
    different width would go unreported and the kernel header's first-declaration-wins dedupe would
    silently pick one.
    """
    seen: dict[str, tuple] = {}  # name -> signature key
    seen_constant_types: dict[str, tuple | None] = {}
    for program, path in zip(programs, ev_paths):
        for fd in program.foreigns:
            if not getattr(fd, "is_bind", False):
                continue
            sig = (
                tuple(_type_key(p.type) for p in fd.params),
                _type_key(fd.return_type),
                tuple(_type_key(er.type) for er in fd.extra_returns),
            )
            if fd.name in seen:
                if seen[fd.name] != sig:
                    _report(
                        2097, str(path), getattr(fd, "line", 0), getattr(fd, "col", 0) or 0, at=fd
                    )
            else:
                seen[fd.name] = sig
        for constant in getattr(program, "foreign_constants", None) or []:
            type_key = _type_key(constant.type)
            if constant.name in seen_constant_types:
                if seen_constant_types[constant.name] != type_key:
                    _report(
                        2097,
                        str(path),
                        getattr(constant, "line", 0),
                        getattr(constant, "col", 0) or 0,
                        at=constant,
                    )
            else:
                seen_constant_types[constant.name] = type_key


# ── the C signature catalog ──────────────────────────────────────────────────
#
# Every FOREIGN BIND and FOREIGN BIND CONSTANT of the module, compared with the C
# it names in the module's catalog. The driver has loaded the catalog onto the
# manifest (E9064 if it was not there); the comparison itself is
# `common/c_catalog`, which is pure. Under EV_C_CATALOG=report the findings are
# recorded for the census (`driver/c_catalog.write_census`) and nothing fails.

# The UNSAFE handle family parses as its bare name.
_UNSAFE_NAMES = {"HANDLE": "UNSAFE.HANDLE", "MUTEX": "UNSAFE.MUTEX", "CONDVAR": "UNSAFE.CONDVAR"}


def _catalog_arg(
    name: str,
    t,
    is_load: bool,
    shape,
    enum_names: "frozenset[str]" = frozenset(),
    aggregates: "dict[str, str] | None" = None,
    ref: str = "",
) -> c_catalog.BindArg:
    """Does:    builds the catalog's view of one binding parameter or return.
    When:    _catalog_sig.
    Expects: name: the slot's name. t: its TypeRef. is_load: whether it is LOAD. shape: its
             foreign_bounds.Shape. enum_names: the module's enums. aggregates: this module's STRUCT
             / UNION names -> C aggregate spelling, or None. ref: how it is lent.
    Returns: a c_catalog.BindArg. A scalar ENUM is checked as `int32`; an UNSAFE
             handle by its `UNSAFE.` name; `ref` is kept only for an aggregate.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    type_name = getattr(t, "name", None) or ""
    # An ENUM crosses as its int32 value, so C is checked against
    # an int32 — its width and sign — not left unchecked under the enum's own name.
    if type_name in enum_names and shape is foreign_bounds.Shape.SCALAR and not is_load:
        type_name = "int32"
    # A STRUCT or UNION of this module is the C aggregate the header defines for it.
    aggregate = (aggregates or {}).get(type_name, "")
    return c_catalog.BindArg(
        name,
        _UNSAFE_NAMES.get(type_name, type_name),
        shape,
        is_load,
        aggregate=aggregate,
        ref=ref if aggregate else "",
    )


def _lent(p) -> str:
    """Does:    reads how a parameter is lent.
    When:    _catalog_sig.
    Expects: p: a parameter.
    Returns: "write" for MUTABLE REFERENCE, "read" for REFERENCE, "" otherwise; on the parameter or
             its TypeRef.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = getattr(p, "type", None)
    if getattr(p, "is_mutable_reference", False) or getattr(t, "is_mutable_reference", False):
        return "write"
    if getattr(p, "is_reference", False) or getattr(t, "is_reference", False):
        return "read"
    return ""


def _catalog_sig(
    fd, enum_names: "frozenset[str]" = frozenset(), aggregates: "dict[str, str] | None" = None
) -> c_catalog.BindSig:
    """Does:    builds the C-side signature a binding should have, for comparison with the C
             catalog.
    When:    check_against_c_catalog, for each binding.
    Expects: fd: a FOREIGN BIND declaration. enum_names, aggregates: as for _catalog_arg.
    Returns: a c_catalog.BindSig. A generic bind's `T` parameter is a `void *`; its compiler-filled
             `LAYOUT OF T` is two `size_t` and `ELEMENT OF T` one pointer, at their positions;
             `RETURNS [MUTABLE] REFERENCE T` returns a `void *`, `RETURNS T` adds a trailing `void
             *out` and returns nothing. A void or STATUS return has no return.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    tparams = set(getattr(fd, "type_params", None) or ())
    params = list(
        # `LOAD T out` crosses as the element's address, a `void *`, like a handle
        c_catalog.BindArg(bp.name, "UNSAFE.HANDLE", foreign_bounds.Shape.SCALAR, False)
        if getattr(p.type, "name", None) in tparams
        else _catalog_arg(bp.name, p.type, bp.is_load, bp.shape, enum_names, aggregates, _lent(p))
        for bp, p in zip(_bind_params(fd.params), fd.params)
    )
    # A generic bind's compiler-filled parameters are C parameters too, at
    # their positions: `LAYOUT OF T` is two `size_t` (size, alignment), `ELEMENT OF
    # T` one pointer (`const EvElem *`).
    for f in sorted(getattr(fd, "facts", None) or (), key=lambda f: f.fact_pos):
        at = f.fact_pos + sum(1 for g in fd.facts if g.fact_pos < f.fact_pos and g.fact == "layout")
        if f.fact == "layout":
            params[at:at] = [
                c_catalog.BindArg(f.name + "Size", "C.size_t", foreign_bounds.Shape.SCALAR, False),
                c_catalog.BindArg(f.name + "Align", "C.size_t", foreign_bounds.Shape.SCALAR, False),
            ]
        else:
            params[at:at] = [
                c_catalog.BindArg(f.name, "UNSAFE.HANDLE", foreign_bounds.Shape.SCALAR, False)
            ]
    rt = fd.return_type
    returns = None
    if (
        rt is not None
        and getattr(rt, "name", None) in tparams
        and not getattr(rt, "is_array", False)
    ):
        if getattr(fd, "returns_is_reference", False) or getattr(
            fd, "returns_is_mutable_reference", False
        ):
            # `RETURNS [MUTABLE] REFERENCE T`: C returns the T's address, a `void *`
            returns = c_catalog.BindArg(
                getattr(fd, "return_name", "") or "",
                "UNSAFE.HANDLE",
                foreign_bounds.Shape.SCALAR,
                False,
            )
        else:
            # `RETURNS T`: C writes the T's bytes through a trailing `void *out` and
            # returns nothing — C cannot return a value whose size it does not know
            params.append(
                c_catalog.BindArg("out", "UNSAFE.HANDLE", foreign_bounds.Shape.SCALAR, False)
            )
    elif rt is not None and getattr(rt, "name", None) not in (None, "void", "STATUS"):
        shape = (
            foreign_bounds.Shape.ARRAY
            if getattr(rt, "is_array", False)
            else foreign_bounds.Shape.SCALAR
        )
        returns = _catalog_arg(getattr(fd, "return_name", "") or "", rt, False, shape)
    return c_catalog.BindSig(
        fd.name, tuple(params), returns, owned_return=getattr(fd, "owned_return", None) is not None
    )


def check_against_c_catalog(programs, ev_paths, manifest) -> None:
    """Does:    compares every FOREIGN BIND, FOREIGN_TYPE body field and FOREIGN BIND CONSTANT of
             the module with the C it names in the module's catalog.
    When:    module_structure_diagnostics.check_module_source_set;
             tests/test_foreign_scalar_analyze.py, tests/test_native_array_phase1.py.
    Expects: programs: every file's Program. ev_paths: their paths. manifest: the module manifest,
             carrying `c_catalog` (loaded by the driver; E9064 if it was not there),
             `c_catalog_report` and `c_catalog_findings`.
    Returns: nothing.
    Mutates: each concrete FOREIGN_TYPE bind's `category`, from the catalog; each binding's
             `c_catalog_agrees`, `c_params` and `c_return`; under report mode,
             manifest.c_catalog_findings.
    Fails:   does nothing in single-file mode (no catalog). Under EV_C_CATALOG=report the findings
             are recorded for the census and nothing fails; uncoded findings are census-only.
    Errors:  the first coded finding's E#### (E2161 to E2167) at the node it names; fatal, so the
             build fails. With no CES engine, a ValueError.
    """
    catalog = getattr(manifest, "c_catalog", None)
    if catalog is None:
        return  # single-file mode: no module, no catalog
    foreign_types: dict[str, str | None] = {}
    for p in programs:
        for tb in getattr(p, "foreign_type_binds", []):
            foreign_types[tb.name] = tb.cpp_type if tb.kind == "concrete" else None
            # The catalog, not the spelling, decides what the C type is. These are the
            # declarations the merged program carries (parse/driver._merge_programs
            # extends, never copies), so typing, the type universe and the confinement
            # rules all read this stamp.
            if tb.kind == "concrete" and tb.cpp_type is not None:
                tb.category = c_catalog.classify_foreign(tb.cpp_type, catalog)
    # A FOREIGN_TYPE the catalog finds is a struct, union or array held by value never comes
    # back by value either (I.N(h.x)); the category is known only from here on.
    by_value = frozenset(
        tb.name
        for p in programs
        for tb in getattr(p, "foreign_type_binds", [])
        if getattr(tb, "category", None) == "aggregate"
    )
    if by_value:
        for p, path in zip(programs, ev_paths):
            for fd in p.foreigns:
                if getattr(fd, "is_bind", False):
                    _refuse_struct_returns(fd, by_value, str(path))
    enum_names = frozenset(e.name for p in programs for e in (getattr(p, "enums", None) or []))
    # This module's STRUCTs and UNIONs, as the C aggregates its header defines. A
    # dependency's is not here, and a binding lending one stays unchecked.
    module = getattr(manifest, "name", "") or ""
    aggregates = {
        s.name: f"struct {c_catalog.envzn_c_name(module, s.name)}"
        for p in programs
        for s in (getattr(p, "structs", None) or [])
        if not getattr(s, "type_params", None)
    }  # a STRUCT[T] has no one C name
    aggregates.update(
        {
            u.name: f"union {c_catalog.envzn_c_name(module, u.name)}"
            for p in programs
            for u in (getattr(p, "unions", None) or [])
        }
    )
    found: list = []
    for p, path in zip(programs, ev_paths):
        for fd in p.foreigns:
            if not getattr(fd, "is_bind", False):
                continue
            findings = list(
                c_catalog.check_bind(
                    _catalog_sig(fd, enum_names, aggregates), catalog, foreign_types
                )
            )
            for f in findings:
                found.append((str(path), getattr(fd, "line", 0), f, _finding_node(fd, f)))
            # The positive branch, recorded on the binding: this
            # runs before the verdict ledger opens, so foreign_proofs reads the verdict.
            fd.c_catalog_agrees = not findings and not manifest.c_catalog_report
            # The C prototype the binding was checked against, carried onto the EvIR
            # (`IrForeignBind.c_params` / `c_return`) so a backend reads the C side of
            # each crossing from one producer: the C type per crossing comes from the catalog.
            entry = (catalog.get("functions") or {}).get(fd.name)
            if isinstance(entry, dict):
                fd.c_params = tuple(entry.get("params") or ())
                fd.c_return = entry.get("returns")
        # Each field a FOREIGN_TYPE body declares, against the C type C gives it (P4).
        for tb in getattr(p, "foreign_type_binds", []):
            if tb.kind != "concrete" or tb.cpp_type is None:
                continue
            for fdecl in getattr(tb, "fields", None) or []:
                mismatch = c_catalog.check_field(
                    tb.cpp_type,
                    fdecl.name,
                    getattr(getattr(fdecl, "type", None), "name", "") or "",
                    catalog,
                    foreign_types,
                )
                if mismatch is not None:
                    found.append((str(path), getattr(fdecl, "line", 0), mismatch, fdecl))
        for cd in getattr(p, "foreign_constants", []):
            sig = c_catalog.ConstSig(cd.name, getattr(cd.type, "name", "") or "")
            for f in c_catalog.check_constant(sig, catalog):
                found.append((str(path), getattr(cd, "line", 0), f, cd))
    if manifest.c_catalog_report:
        manifest.c_catalog_findings.extend(found)
        return
    # The first coded finding stops the build, at the parameter, return or binding it
    # names, like every other FOREIGN BIND code here. The uncoded rules are census-only.
    for src, line, f, node in found:
        if f.code is None:
            continue
        at_line = getattr(node, "line", 0) or line
        at_col = getattr(node, "col", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(f.code, src, at_line, at_col, detail=f.detail, at=node)
        raise ValueError(f"line {at_line}: E{f.code} {f.detail}")


def _finding_node(fd, f):
    """Does:    picks the AST node a catalog finding points at.
    When:    check_against_c_catalog.
    Expects: fd: the binding. f: a catalog finding.
    Returns: the binding when the finding has no index; the return type (else the binding) for a
             negative index; else the parameter at that index, or the binding when out of range.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if f.index is None:
        return fd
    if f.index < 0:
        return fd.return_type if fd.return_type is not None else fd
    return fd.params[f.index] if f.index < len(fd.params) else fd


def _owned_return_shape(rt) -> bool:
    """Does:    tests whether a return is one the `$*` / `$(freer)` marker can own: `String`,
             `String[]`, or a `Dictionary[String, String, H]`.
    When:    validate_foreign_bind_decls, for E2093.
    Expects: rt: the return TypeRef, or None.
    Returns: True for those shapes; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if rt is None:
        return False
    if rt.name == "String":
        return True  # covers `String[]` (is_array on a String)
    params = list(getattr(rt, "params", None) or [])
    return (
        rt.name == "Dictionary"
        and not getattr(rt, "is_array", False)
        and len(params) >= 2
        and all(
            getattr(p, "name", None) == "String" and not getattr(p, "is_array", False)
            for p in params[:2]
        )
    )


def validate_element_facts_kernel_only(program, module_name: str, src: str = "") -> None:
    """Does:    rejects `ELEMENT OF T` in a FOREIGN BIND outside the ENVZN kernel, and vouches
             ELEMENT_FACTS_KERNEL_ONLY for each binding that passes.
    When:    the analyzer pipeline, through the pass pipeline_definition registers;
             tests/test_obligation_applicability.py.
    Expects: program: the analyzed Program. module_name: the module being compiled. src: the
             fallback source path.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch: every kernel binding that owes the
             obligation, and every first-party binding outside the kernel with no ELEMENT fact.
    Fails:   skips a dependency's binding (`resolved_from`). `LAYOUT OF T` is legal in every module.
    Errors:  E2174 at the first ELEMENT fact outside the kernel; fatal, so the build fails. With no
             CES engine, a ValueError.

    It hands C the drop / clone / compare functions of live Envzn values, and a C library that drops
    twice or clones into a live slot breaks the memory-safety floor from outside the language; the
    array floor is written to that contract, an arbitrary library is not. So, like `UNION` (E6062),
    it is kernel-only. `LAYOUT OF T` is two integers (T's size and alignment) and is legal in every
    module.
    """
    if module_name == "ENVZN":
        for fd in getattr(program, "foreigns", None) or []:
            _ledger = getattr(program, "verdict_ledger", None)
            # An imported dependency's bind owes nothing here (a_modules_own_binding).
            if (
                _ledger is not None
                and _ledger.has_entry(fd)
                and _ledger.entry_of(fd).owes("ELEMENT_FACTS_KERNEL_ONLY")
            ):
                from compiler.analyze.acceptance.obligations import ELEMENT_FACTS_KERNEL_ONLY
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, fd, ELEMENT_FACTS_KERNEL_ONLY, "foreign_bind")
        return
    for fd in getattr(program, "foreigns", None) or []:
        if getattr(fd, "resolved_from", ""):
            continue  # a dependency's binding (the kernel's, reached by an instance)
        if not any(fact.fact == "element" for fact in getattr(fd, "facts", None) or ()):
            _ledger = getattr(program, "verdict_ledger", None)
            if _ledger is not None and _ledger.has_entry(fd):
                from compiler.analyze.acceptance.obligations import ELEMENT_FACTS_KERNEL_ONLY
                from compiler.analyze.acceptance.proof import vouch

                vouch(program, fd, ELEMENT_FACTS_KERNEL_ONLY, "foreign_bind")

        for fact in getattr(fd, "facts", None) or ():
            if fact.fact != "element":
                continue  # LAYOUT OF T: legal in every module
            if ces._ces:
                ces._ces.report_fatal(
                    2174,
                    getattr(fd, "source_file", "") or src,
                    getattr(fact, "line", 0) or getattr(fd, "line", 0) or 0,
                    getattr(fact, "col", 0) or 0,
                    at=fact,
                )
            raise ValueError(
                f"E2174: module {module_name!r} binds `{fd.name}` with "
                f"`{fact.fact.upper()} OF {fact.type.name}`, a kernel-only parameter."
            )
