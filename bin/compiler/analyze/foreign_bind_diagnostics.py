# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_bind_diagnostics.py — V1 Part E FOREIGN BIND validation
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_bind_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Analyzer-side checks on `FOREIGN BIND` declarations per V1 Part E
#   (CONSTITUTION §17 "FOREIGN — C/C++ Interoperability"). Enforces the
#   boundary-type catalogue at every param / return position, the
#   ByteBuffer-as-parameter-only restriction, the owned-return marker
#   constraint, the SETS_ERRNO needs-a-value-slot rule, the CONSTANT-
#   must-be-integer-primitive rule, and the cross-file conflicting-
#   redeclaration check. Legacy bodyless `FOREIGN` declarations keep the
#   older `Foreign_Parameters` rule and are checked in
#   analyze/cross_module_diagnostics._validate_all_foreigns.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes raised — E2090, E2091, E2092, E2093, E2094, E2095, E2096,
#   E2097, E2101, E2154. The boundary-type predicate `_is_boundary_type` knows
#   the four classes that legitimately cross a C boundary: the scalar
#   set (`_SCALAR_BOUNDARY` — int/float/boolean/byte primitives plus
#   String); ByteBuffer as parameter only; the `opaque` primitive and
#   per-file `OPAQUE` type binds; UNSAFE-adjective primitives (Phase 8
#   — UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR lower to a raw
#   void*-backed wrapper); and Envzn STRUCTs whose every field is
#   transitively boundary-legal (E2096 fires when a field isn't).
#
#   The LOAD parameter modifier (V1 Part E, §21) admits a single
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
#
#   ─ Boundary-type machinery
#       _is_boundary_type(t, position, module_structs, opaque_names, _visiting)
#       _classify_fail(t, position, module_structs, opaque_names)
#       _type_key(t)                     — hashable redecl signature key
#
#   ─ Public entries
#       validate_foreign_bind_decls(program, path, module_structs)
#                                          — per-file E2090–E2096 checks
#       validate_foreign_bind_redeclarations(programs, ev_paths)
#                                          — cross-file E2097 check
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.foreign_bind_diagnostics — V1 Part E analyzer checks for the
`FOREIGN BIND` family (CONSTITUTION §17 "FOREIGN — C/C++ Interoperability").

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
  E2154  a 1-D native array parameter C has no way to find the end of (gh #412)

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
# Derived from the primitive registry (2026-09-15). The hand-written list this
# replaces named EIGHT integers and was never updated when `int128`/`uint128`
# graduated to V1 on 2026-06-02 — so a FOREIGN BIND over a 128-bit integer was
# not recognised as an integer for three months. `_SCALAR_BOUNDARY` below builds
# on this set, so the gap propagated there too.
_INT_TYPES: frozenset = primitives.names_of_kind(*primitives.INT_KINDS)
# Scalar primitives that cross a FOREIGN BIND boundary directly.
# `binary` joins `byte` here: an octet is exactly as boundary-legal as
# the `uint8` it shares a representation with, and `binary[]` was already
# admitted as an ARRAY element (`_VA_BOUNDARY_ELEMS` below) while the SCALAR
# spelling was not — so `FOREIGN BIND f(binary v)` was rejected while
# `FOREIGN BIND f(binary[] v)` passed. That asymmetry was invisible only
# because `byte` covered the scalar case. `byte` itself leaves in Phase 1B,
# with the primitive; ADDING is all Phase 1A needs, and adding only is what
# keeps this change promotable on its own against an unconverted kernel.
_SCALAR_BOUNDARY = _INT_TYPES | frozenset({"float32", "float64", "boolean", "binary"})

# #5: the C-ABI boundary types (`C.size_t`, `C.ssize_t`, `C.long`,
# `C.unsignedLong`, `C.mode_t`). Kept SEPARATE from `_SCALAR_BOUNDARY` deliberately:
# `_VA_BOUNDARY_ELEMS` is derived by subtracting from that set, so folding
# these in would silently admit `C.size_t[]` as a value-array element and take
# on the `call_args.py:_FFI_BUFFER_ELEMS` keep-in-sync obligation for a form
# nothing needs yet. Derived from primitives.py's `c_abi` kind.
_C_ABI_BOUNDARY = frozenset(p.name for p in primitives.all_active() if p.kind == "c_abi")


def _check_c_abi_placement(program, path) -> None:
    """#5 (E2143): a C-ABI type (`C.size_t` &c.) is admissible ONLY inside a
    FOREIGN / FOREIGN BIND declaration.

    Only ordinary method params and returns need checking here. Every other
    position is already blocked earlier and more cheaply (measured 2026-08-06):
    a local declaration is a parse error, a class field is E1008. But a method
    signature accepted one SILENTLY and emitted it — putting a
    platform-variable width into ordinary Envzn code, which is exactly what
    I.D.x forbids."""
    src = str(path)
    # Every ordinary signature: a class's METHODs, INITs and CONVERSIONS
    # operators, and every INTERFACE signature. This read `cls.inits`, which no
    # ClassDecl has (it is `init` + `extra_inits`), so no INIT was ever checked,
    # nor any operator or interface signature (Phase 7 of 11, step 16).
    from compiler.analyze.control_flow_scope import owner_params
    from compiler.analyze.support import _all_inits

    hosts: list = []
    for cls in getattr(program, "classes", []) or []:
        hosts += list(getattr(cls, "methods", []) or [])
        hosts += _all_inits(cls)
        hosts += list(getattr(cls, "operators", []) or [])
    for iface in getattr(program, "interfaces", []) or []:
        hosts += list(getattr(iface, "methods", []) or [])
    # DEAD-CANDIDATE 2026-10-10 — the member list replaced above:
    # for cls in getattr(program, "classes", []) or []:
    #     members = list(getattr(cls, "methods", []) or [])
    #     members += list(getattr(cls, "inits", []) or [])
    #     for m in members:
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
    """The FOREIGN_TYPE BIND handle names this file declares (a pointer return)."""
    return {tb.name for tb in getattr(program, "foreign_type_binds", []) or []}


def _returns_col(fd) -> int:
    """The column of the RETURNS list, for the codes that judge its SHAPE.

    E2094 is a verdict on what the binding returns, so the caret belongs on the
    return type rather than on the `FOREIGN` keyword thirty characters to its
    left. The void arm has no return type to point at and falls back to the
    declaration, which is the right answer there: the fault IS the absence."""
    rt = getattr(fd, "return_type", None)
    return (getattr(rt, "col", 0) or 0) if rt is not None else (getattr(fd, "col", 0) or 0)


def _returns_node(fd):
    """The node `_returns_col` measures — the return type, else the binding."""
    rt = getattr(fd, "return_type", None)
    return rt if rt is not None else fd


def _report(code: int, src: str, line: int, col: int = 0, at=None) -> None:
    """Report a FOREIGN BIND diagnostic. With CES live, route through it;
    in pass-unit tests (`ces._ces` is None) the harness contract is to
    surface the `E<code>` through a ValueError. Either way the violation
    aborts the per-file walk — matching legacy FOREIGN validation, which
    also raises on the first offending declaration.

    THE COLUMN IS A PARAMETER, not a hardcoded 0 (2026-09-23). Every FOREIGN
    code in this file reported `file:LINE:0` — a line with no column and so no
    caret, the degraded point form — because this one helper passed a literal
    zero for all eight of them. Each caller has the offending node in scope and
    can say exactly WHICH part of the declaration is wrong: the parameter whose
    type cannot cross, the return type, the extra-return slot, the binding
    itself. `col` defaults to 0 so a caller with genuinely no node degrades to
    the old behaviour rather than lying about a position."""
    if ces._ces:
        ces._ces.report_fatal(code, src, line, col, at=at)
    raise ValueError(f"line {line}: FOREIGN BIND boundary violation — see E{code}.")


def _is_boundary_type(
    t,
    position: str,
    module_structs: dict,
    opaque_names: frozenset,
    _visiting=None,
    enum_names: frozenset = frozenset(),
) -> bool:
    """True when TypeRef `t` may cross a FOREIGN BIND boundary at `position`
    ("param", "return", or "field" for a crossed STRUCT's members).

    See §17 "Envzn <-> C type mapping" and "Structs at the boundary"."""
    if t is None or t.name == "void":
        return True  # void return
    # Value-array (and #31 ND-array, below) of a blittable scalar primitive:
    # admit at parameter position. The C ABI lowering passes a `T*` (via
    # `.data()` or `.mutable_data()` when LOAD is set); any length/dim/stride
    # is passed as an explicit companion param (the caller writes it — the
    # compiler does not synthesize it). The element set is the char/byte family
    # plus every fixed-width numeric primitive (ints + float32/float64) — the
    # blittable-scalar-buffer types that have a C-ABI pointer meaning; `boolean`
    # is excluded: `boolean[]` is legal Envzn (I.J(k), amended 2026-11-29), but
    # handing one to C as `_Bool*` is not yet decided. This is the BLAS/LAPACK enablement
    # (Enh #277: `double*`/`int*` operands, `float64[,]` matrices). Returns of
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
        # V1 Part E (foreignSurfaceSmoke / Regex deferral): a `String[]` crosses
        # as a NULL-terminated `const char**` at param + return — the array-at-
        # the-boundary form (bind-spec.md §16). Other element arrays (besides the
        # char-family value-arrays admitted at param above) still never cross.
        if t.name == "String" and position in ("param", "return"):
            return True
        return False  # other arrays never cross
    if getattr(t, "is_ndarray", False):
        # #31 dense N-D array (`float64[,]` / `[m,n]` / `[3,4]`) crosses at PARAM
        # position as its raw contiguous column-major buffer pointer (`.data()` /
        # `.mutable_data()`) — the same blittable-scalar element set as value-
        # arrays (Enh #277: LAPACK/BLAS matrix operands, no boundary transpose).
        # This guard MUST precede the scalar-name check below: an ND array's
        # `t.name` is its element (e.g. "float64"), so without it the array would
        # be wrongly accepted as a bare scalar and then mis-emitted. Never crosses
        # at return/field (same structural reason as value-arrays).
        return position == "param" and t.name in _VA_BOUNDARY_ELEMS
    # V1 Part E Phase 8 — UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR
    # cross the FFI boundary as `_UnsafeHandle<T>` (a struct holding
    # a raw void*). All UNSAFE primitive names are boundary-legal at
    # any position (param / return / field) since the wrapper is
    # ABI-equivalent to a pointer.
    if "UNSAFE" in getattr(t, "runtime_adjectives", []):
        return True
    name = template_uses.head(t)  # M2: a Dictionary instance is a Dictionary
    # #5: C-ABI boundary types cross at param and return, NEVER at field. They
    # exist only to name a C type at the boundary; a crossed STRUCT holding one
    # would put a platform-variable width into Envzn storage, which is exactly
    # what the not-storable rule forbids.
    if name in _C_ABI_BOUNDARY:
        return position in ("param", "return")
    if name in _SCALAR_BOUNDARY or name == "String":
        return True
    if name == "ByteBuffer":
        return position == "param"  # parameter-only
    # An ENUM crosses as its int32 value (Brian, 2026-11-12), at PARAMETER position
    # only: C cannot be trusted to hand back one of the enum's cases, and an
    # out-of-range value would break MATCH's exhaustiveness.
    if name in enum_names and not getattr(t, "is_array", False):
        return position == "param"
    if name == "opaque" or name in opaque_names:
        return True
    if name == "Dictionary" and position in ("param", "return"):
        # V1 Part E (foreignSurfaceSmoke / Regex deferral): a
        # `Dictionary[String, String, H]` crosses as a NULL-terminated
        # `const char**` of alternating key,value,...,NULL entries. Restricted to
        # String keys + values (the char** convention); the hasher type-arg is
        # immaterial at the boundary. (bind-spec.md §16.)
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


def _classify_fail(
    t,
    position: str,
    module_structs: dict,
    opaque_names: frozenset,
    enum_names: frozenset = frozenset(),
) -> int | None:
    """Return the diagnostic code for a non-boundary type at `position`,
    or None when the type is boundary-legal."""
    if _is_boundary_type(t, position, module_structs, opaque_names, enum_names=enum_names):
        return None
    if t is not None and t.name in module_structs:
        return 2096  # STRUCT, bad field
    if t is not None and t.name == "ByteBuffer" and position == "return":
        return 2092  # ByteBuffer return
    return 2090 if position == "param" else 2091


def _bind_params(params) -> list[foreign_bounds.BindParam]:
    """The AST parameters of one FOREIGN BIND, reduced to what the gh #412
    bounds rule reads. `T[]`, `T[N]` and `T[N+]` are the 1-D native arrays
    (only `T[]`/`T[N+]` set `is_array`; `T[N]` sets one `fixed_dims` entry); an
    N-D array or a chained `T[2][3]` is never classified."""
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
    """Is `t` the generic bind's own type parameter, as one element (not an array)?"""
    return (
        t is not None
        and t.name in (getattr(fd, "type_params", None) or ())
        and not getattr(t, "is_array", False)
        and not t.fixed_dims
        and not getattr(t, "is_ndarray", False)
    )


def _type_key(t) -> tuple | None:
    """Hashable signature key for a TypeRef (conflicting-redecl compare)."""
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
    """Per-file Part E checks for one parsed Program. `module_structs` is the
    module-wide {name: StructDecl} map (STRUCTs may live in structs.ev)."""
    src = str(path)
    # #5 (E2143): C-ABI types are FOREIGN-only. Checked FIRST and for every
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
            # back the address of a T it owns (§2.1). Any other type has no Envzn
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
            # A FOREIGN parameter takes no mode, except a STRUCT (§19.6 item 3,
            # Brian 2026-11-02): `REFERENCE S` / `MUTABLE REFERENCE S` cross as
            # `const S *` / `S *`. Any other moded parameter is still E1143.
            if getattr(param, "is_reference", False) or getattr(
                param, "is_mutable_reference", False
            ):
                t = param.type
                # A generic bind's own `T` by REFERENCE (`ev_ndarr_fill[T](…, REFERENCE T v,
                # ELEMENT OF T)`): the element's address, `const void *` (§19.2).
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
                # #5: a C-ABI SCALAR is the third LOAD-admissible form — the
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
                # element through its address (native-array-primitive-design §19.2,
                # `ev_arr_remove[T]`; Brian 2026-11-02).
                is_element_out = (
                    t is not None
                    and t.name in (getattr(fd, "type_params", None) or ())
                    and not getattr(t, "is_array", False)
                    and not t.fixed_dims
                    and not getattr(t, "is_ndarray", False)
                )
                if not (is_value_array or is_typed_handle or is_c_abi_scalar or is_element_out):
                    _report(2101, src, line, getattr(param, "col", 0) or 0, at=param)
                # #5 (W2146): a 64-bit FIXED-WIDTH out-param is a portability
                # trap. The compiler never sees the C prototype (a bind emits
                # no C++ signature — clang type-checks against the module's
                # headers), so this is a SMELL rule, not a mismatch check.
                # `int64`/`uint64` lower to `long long` flavours while C's
                # `size_t`/`long` are `long` flavours — and which one matches
                # FLIPS between macOS and Linux. The 32-bit case is deliberately
                # NOT flagged: `uint32_t` is `unsigned int` everywhere we build.
                if t is not None and getattr(t, "name", None) in ("int64", "uint64") and ces._ces:
                    ces._ces.report_warning(2146, src, line, 0, at=fd)
                # LOAD bypasses the standard boundary-type predicate;
                # the value-array is the boundary type when LOAD-marked.
                continue
            if _is_own_element(fd, param.type):
                continue  # a plain `T v`: the value's bytes, moved to C (§2.1)
            code = _classify_fail(param.type, "param", module_structs, opaque_names, enum_names)
            if code is not None:
                _report(code, src, line, getattr(param, "col", 0) or 0, at=param)

        # gh #412 (E2154): every 1-D native array must say where it ends — the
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
        if rt is not None and rt.name != "void" and not _is_own_element(fd, rt):
            # (a generic bind's own `T` returns as a borrow or a trailing out, §2.1)
            code = _classify_fail(rt, "return", module_structs, opaque_names, enum_names)
            if code is not None:
                _report(code, src, line, getattr(rt, "col", 0) or 0, at=rt)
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
        # can be handed: `String`, and (gh #384) the two NULL-terminated
        # `const char**` forms, `String[]` and `Dictionary[String, String, H]`,
        # where the binding frees every element and then the array.
        if fd.owned_return is not None and not _owned_return_shape(rt):
            _report(2093, src, line, getattr(fd, "col", 0) or 0, at=fd)

        # SETS_ERRNO needs a value slot — a void binding has none.
        if fd.sets_errno_sentinel is not None and (rt is None or rt.name == "void"):
            _report(2094, src, line, _returns_col(fd), at=_returns_node(fd))

        # A PIPE IS SPELLED, NEVER INFERRED (Brian, 2026-09-22). `SETS_ERRNO`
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
        # The positive branch (Phase 9 of 11, step 4): every check above passed. This
        # runs per file before the verdict ledger opens, so the verdict is recorded
        # on the binding and foreign_proofs reads it.
        fd.boundary_checked = True

    for fc in getattr(program, "foreign_constants", []):
        if fc.type is None or fc.type.name not in _INT_TYPES:
            _report(2095, src, getattr(fc, "line", 0), getattr(fc, "col", 0) or 0, at=fc)


def validate_foreign_bind_redeclarations(programs, ev_paths) -> None:
    """Cross-file check: a FOREIGN BIND name redeclared in another file must
    carry an identical signature (E2097). FOREIGN scope is per file (§17), so
    two files of one module may each bind the same C symbol; the module
    emits ONE definition for it, and this is the check that makes that one
    definition honest — the emitter never chooses between two shapes.

    A `FOREIGN BIND CONSTANT` is covered the same way (added 2026-09-08 with
    Phase 3.5(d) of the literal-typing design): its signature is its type.
    Before this, a constant re-bound at a different width in a second file
    was never reported, and the kernel header's first-declaration-wins
    dedupe silently picked one."""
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


# ── the C signature catalog (c-signature-catalog-design.md §5) ───────────────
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
    type_name = getattr(t, "name", None) or ""
    # An ENUM crosses as its int32 value (Brian, 2026-11-12), so C is checked against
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
    """How a parameter is lent: "write" (MUTABLE REFERENCE), "read" (REFERENCE), or ""."""
    t = getattr(p, "type", None)
    if getattr(p, "is_mutable_reference", False) or getattr(t, "is_mutable_reference", False):
        return "write"
    if getattr(p, "is_reference", False) or getattr(t, "is_reference", False):
        return "read"
    return ""


def _catalog_sig(
    fd, enum_names: "frozenset[str]" = frozenset(), aggregates: "dict[str, str] | None" = None
) -> c_catalog.BindSig:
    tparams = set(getattr(fd, "type_params", None) or ())
    params = list(
        # `LOAD T out` crosses as the element's address, a `void *`, like a handle
        c_catalog.BindArg(bp.name, "UNSAFE.HANDLE", foreign_bounds.Shape.SCALAR, False)
        if getattr(p.type, "name", None) in tparams
        else _catalog_arg(bp.name, p.type, bp.is_load, bp.shape, enum_names, aggregates, _lent(p))
        for bp, p in zip(_bind_params(fd.params), fd.params)
    )
    # A generic bind's compiler-filled parameters are C parameters too (§16), at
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
    """Compare every FOREIGN BIND of the module with its C catalog."""
    catalog = getattr(manifest, "c_catalog", None)
    if catalog is None:
        return  # single-file mode: no module, no catalog
    foreign_types: dict[str, str | None] = {}
    for p in programs:
        for tb in getattr(p, "foreign_type_binds", []):
            foreign_types[tb.name] = tb.cpp_type if tb.kind == "concrete" else None
            # The catalog, not the spelling, decides what the C type is (foreign-scalar-type-
            # design §3). These are the declarations the merged program carries
            # (parse/driver._merge_programs extends, never copies), so typing, the type
            # universe and the confinement rules all read this stamp.
            if tb.kind == "concrete" and tb.cpp_type is not None:
                tb.category = c_catalog.classify_foreign(tb.cpp_type, catalog)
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
            # The positive branch (Phase 9 of 11, step 4), recorded on the binding: this
            # runs before the verdict ledger opens, so foreign_proofs reads the verdict.
            fd.c_catalog_agrees = not findings and not manifest.c_catalog_report
            # The C prototype the binding was checked against, carried onto the EvIR
            # (`IrForeignBind.c_params` / `c_return`) so a backend reads the C side of
            # each crossing from one producer (translate/REQUEST_foreign_marshal_ops-DELIVERED.md,
            # Brian 2026-11-02: "the C type per crossing comes from the catalog").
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
    """The AST node a finding points at: the parameter, the return type, or the binding."""
    if f.index is None:
        return fd
    if f.index < 0:
        return fd.return_type if fd.return_type is not None else fd
    return fd.params[f.index] if f.index < len(fd.params) else fd


def _owned_return_shape(rt) -> bool:
    """A return the `$*` / `$(freer)` marker can own: `String`, `String[]`, or a
    `Dictionary[String, String, H]` (gh #384)."""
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
    """E2174: `ELEMENT OF T` outside the ENVZN kernel.

    It hands C the drop / clone / compare functions of live Envzn values, and a C
    library that drops twice or clones into a live slot breaks the memory-safety
    floor from outside the language; the array floor is written to that contract,
    an arbitrary library is not. So, like `UNION` (E6062), it is kernel-only.
    `LAYOUT OF T` is two integers (T's size and alignment) and is legal in every
    module (Brian, 2026-11-03, reversing the kernel-only half of the 2026-10-30
    ruling for LAYOUT; native-array-primitive-design §11)."""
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
