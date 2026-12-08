# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/serialize.py — the `.evir` sidecar CODEC (Step 1: the writer).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.serialize
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Serialize an `IrModule` to `<Module>.evir` and read it back. Today the file is
#   an INERT SHADOW ARTIFACT: it is written on every build and nothing consumes it.
#   Step 2 adds the reader entrance; Step 3 the three consumers (the whole-program
#   memory-safety walk, the closed-world type-switch closure, the monomorphizer).
#
#   Design + evidence: docs/c-backend-sketch/EVIR_SIDECAR_STEP1_WRITER.md.
#
# ── Why a .evir exists at all ────────────────────────────────────────────────
#   A dependency ships SIGNATURES ONLY (`.headers` → empty method bodies), so the
#   borrow / ARC / move / lifetime passes are BLIND at every module seam, and a
#   consumer cannot monomorphize a generic without clang. This is the transport
#   that closes both. It is a SOUNDNESS component, not a convenience (I.A: memory
#   safe is the floor, never traded).
#
# ── The three properties this file must never lose ───────────────────────────
#   1. FIDELITY. serialize → deserialize → frozen-dataclass `==`. Proven over REAL
#      builds — kernel + every smoke — by `run_evir_roundtrip.sh` (the EV_EVIR_ROUNDTRIP
#      gate, hooked in driver/sidecar_writer.py). tests/test_evir_sidecar.py pins the
#      codec's edges (wide ints, floats, sets, the seals); it does NOT prove the corpus,
#      and this header previously claimed it did. It didn't: every round-trip test there
#      ran on a two-node hand-built fixture. The gate is what carries the property.
#   2. DETERMINISM. Same source ⇒ same bytes, in EVERY process. Not cosmetic:
#      reproducible builds are a security property, and the seals, content
#      addressing and caching are all impossible without it.
#   3. TAMPER-EVIDENCE. Head + tail seals over a domain-separated digest, so a
#      corrupt / truncated / stale file fails LOUD, never silently lowering the
#      memory-safety floor it feeds.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   schema() / schema_hash()   — the derived node schema (the FREEZE-KILLER)
#   encode(root) -> bytes      — dense positional body
#   decode(body) -> IrModule   — the inverse (type-directed off the annotations)
#   write_evir(root, path, fp) — body + Tier-0 seals
#   read_evir(path, fp)        — verify seals, then decode
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.evir.serialize — the `.evir` sidecar codec."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import os
import json
import re
import struct
import types
import zlib
import typing
from pathlib import Path

from . import facts as _facts
from . import module as _module
from . import nodes as _nodes
from compiler.common import resolved_type as _rt
from compiler.common.dataclass_fields import is_dataclass as _is_dataclass

# `YYYYMMDD.H` — the date the format changed and one hex digit (0-F) for the
# change on that day. A sidecar whose version differs is refused by name; the
# module that wrote it has to be rebuilt.
#
# THE RULE: every change to the EvIR — a new node, an added or changed attribute,
# a change in what a field's value means — sets this to TODAY's date. The first
# change on a new day is `.0`; each further change that same day adds one to the
# digit. Bump it in the same change, and add a line below saying why.
#   20261014.0 — every TypeId carries a module: the declaring one, or a marker
#                (`<language>`, `<template>`, FOREIGN). A sidecar from before
#                (`EVIR/1`) holds `module=None` for those, and since identity is
#                (name, module) it would half-match: lookups into it miss silently.
#   20261014.1 — template monomorphization, Phase 4 (#76): `IrInterface` gains
#                `template_id` / `instantiated_from`; `facts.instantiations` is a
#                frozenset and each `Instantiation` carries its `site`; the seal
#                digest binds the module name; `_stable_key` sorts nested sets, so
#                the atom order (and the bytes) of an older sidecar differ.
#   20261016.0 — `IrCreate.init_params`: the parameter types of the INIT the
#                analyzer chose for a CREATE, so overloaded constructors (Number's
#                three single-argument INITs) are read, never ranked again.
#   20261016.1 — `IrParam.borrow_slot`: the parameter receives a borrow
#                (`evir/arg_ops.param_is_borrow_slot`), so the argument ownership
#                op is decided and stamped upstream, not re-derived by a backend.
#   20261019.0 — the translate-request batch of 2026-10-19, one bump for all of it:
#                IrAssign.target_type on FOREIGN_TYPE members; Dim.owner; IrVarRef
#                .module; IrConversionOp fn/ns/module; IrLoop.counter_type; IrSuperInit
#                target/implicit; method SYMBOLs (IrMethod/IrMethodSig/IrInit.symbol,
#                IrCreate.init_symbol, MethodId.symbol); catch pads (IrCleanupPad
#                catches/handler_drops/on_no_match/span/catch_all, IrCatchClause with
#                its FNV-1a 64 name_hash, IrTry try_id/catch_all, IrRecover
#                bind_read/span); the program entry (IrModule.main: IrMain, IrMainArgv,
#                IrReportUncaught); and the C++ names out (IrVarRef/IrLet
#                flipped_handle, IrVarRef/IrField.symbol; cpp_name and cpp_field gone).
#   20261021.0 — IDENTITY member lists: `IrField.is_protected`, `IrMethod.is_protected`
#                (gh #471 — PROTECTED read back as PUBLIC) and `IrMethod.descriptors`
#                (the descriptor keywords in source order). IDENTITY(dep::T) lists a
#                dependency type's members from its `.evir`, so both must travel.
#   20261021.1 — `IrStaticValue(key, value)`: a compile-time-constant value built
#                once and read by reference (serde design §4.2 A13). `IDENTITY(…)`
#                lowers to it, so a body that reflects a type carries the node.
#   20261022.0 — C3-fill: `IrAssign.proven_write` (the cell is written inside storage
#                `CREATE(n)` reserved, through `_ev_write_proven_at`) and
#                `IrLoop.fill_after` (the (array, count) whose length is set once the
#                fill loop ends). The analyzer proves the fill; both must travel so a
#                backend reading the sidecar emits the same writes.
#   20261026.0 — `TypeKind` gains NAMESPACE, OPAQUE_DISPATCH and UNKNOWN, the kinds
#                the analyzer's strict type resolution names (compiler stage
#                restructure, Phase 8 of 11), and `TypeUniverse.nested_groups`, the
#                STRUCT/CLASS-nested GROUPs that strict resolution reads; and the
#                supertype edges (`IrClass.extends` / `.implements`, `IrInterface.extends`)
#                are minted from the parser's structured refs, so an edge names the bare
#                parent in its declaring module (`Holder`, not `Holder<int32>`). Enums travel
#                by name and their member set is part of the schema hash, so a sidecar
#                from before is refused.
#   20261027.0 — `ResolvedType.symbol` (a declared type's §9 type symbol) and
#                `ResolvedType.backing` (the kernel value class behind `number`,
#                `complex` and `decimal128`), so a reader names a type and finds a
#                primitive's layout without composing either; and `IrPrimCast`
#                loses `cast_cpp`, the C++ spelling of its own `type` (translate
#                requests drop_symbol #5, primitive_backing #2, primcast_cpp).
#   20261027.1 — a pipe statement states its slots (`IrPipeIf` / `IrPipeWhile`
#                `slot_types`, `slot_owns`), and an `IrDrop` may name a pipe slot
#                (`slot_index`, with `var` the pipe temp): an owned `$=` the success
#                branch does not move is dropped on every exit (translate request
#                pipe_returned_ownership).
#   20261028.0 — the symbols a backend reads instead of composing (translate Tier B):
#                `IrClass` / `IrStruct` .symbol and .drop_symbol, `IrClass` .type_hash
#                and .backs; `IrPanic` .init_params / .init_symbol; `IrStringLit`,
#                `IrIndex` and `IrDuplicate` name the INIT, `__op_index__` and `clone`
#                they call; `IrDrop` .drop_symbol / .drop_dispatch say what a drop
#                calls (requests create_init_symbol, panic_init_symbol,
#                string_literal_init, op_index_symbol, duplicate_clone_symbol,
#                type_descriptor, primitive_backing #1, drop_symbol #1-4).
#   20261028.1 — a SYNCHRONIZED block states its lock (translate Tier D):
#                `IrSynchronized` .acquire_symbol / .release_symbol (the target's
#                `acquire()` / `release()`) and .sync_id, and the new
#                `IrSynchRelease` stands on every exit from the block and as a row of
#                every pad inside it (`IrCleanupPad.drops` admits it); an array
#                literal's owning elements but the last carry a `temp` and are rows
#                of the statement's pad (requests synchronized_release,
#                array_literal_unwind).
#   20261029.0 — a write to an owning UNION arm says it constructs in place
#                (`IrAssign.init_in_place`): the slot holds no live handle, so a
#                backend stores without dropping the old bytes (the new opaque and
#                FormatArgument, formatter-opaque-plan Phase 3). Also in this
#                format: `IrFormatObject` (a format call's handle argument) and
#                `IrWhenImplements.test_type` widened to `TypeId | ResolvedType`
#                (a body generic over the WHEN target carries the type parameter).
#
# ── 2026-10-29: THE FORMAT IS ITS SCHEMA HASH — the hand-kept version is retired ──
# The log above is history. A hand-typed version beside a DERIVED hash was a second
# name for one fact, kept in step by a pinned table in a test, and the two drifted
# (2026-10-16, -10-29). The format's identity is now `schema_hash()` alone, which
# every head seal already carries: a sidecar from another schema is refused by
# that hash and rebuilt by epm (its dependency check reads the hash). The head
# token is the bare magic `EVIR`; a head still carrying `EVIR/<date>` is a sidecar
# from before this change, and is refused by name.
# DEAD-CANDIDATE 2026-10-29 — the hand-kept version and the domain built from it.
# EVIR_VERSION = "20261029.0"
# _DOMAIN = f"ENVZN-EVIR-{EVIR_VERSION}".encode()
_MAGIC = "EVIR"
_END = "EVIR-END"
_DOMAIN = b"ENVZN-EVIR"  # domain separation; the digest also binds the schema
# hash, so it can never be replayed across schemas
_ZLIB_LEVEL = 6  # 9.7x on the kernel; level 9 buys <1% for 3x the time
_ENC = "zlib"  # head-seal `enc=` token; absent ⇒ an older PLAIN body
_SAFE_INT = 2**53  # a JSON number is an IEEE double past this

_SCHEMA_MODULES = (_nodes, _rt, _module, _facts)

_FP_CACHE: str | None = None
_IR_FP_CACHE: str | None = None


def ir_fingerprint_cached() -> str:
    """Does:    returns `ir_fp` for THIS compiler, computed once per process.
    When:    seal, writing the `ir=` token of every head seal.
    Expects: nothing.
    Returns: the fingerprint string from `ir_fingerprint.ir_fingerprint` over the compiler
             package.
    Mutates: _IR_FP_CACHE, set on the first call.
    Fails:   never.
    Errors:  none of its own; an error from `ir_fingerprint` propagates.

    Narrow by construction: it hashes only the files that write a field the walk
    trusts. A reworded diagnostic moves `compiler_fp` and every sidecar with it;
    it does not move this.
    """
    global _IR_FP_CACHE
    if _IR_FP_CACHE is None:
        from pathlib import Path as _P
        from .ir_fingerprint import ir_fingerprint as _irfp

        _IR_FP_CACHE = _irfp(_P(__file__).resolve().parent.parent)
    return _IR_FP_CACHE  # compiler fingerprint — computed once per process


class EvirFormatError(Exception):
    """The file is unreadable, corrupt, truncated, or written by another compiler.

    ALWAYS fatal. A `.evir` feeds the memory-safety walk, so a file we cannot fully
    trust must never be half-trusted — see read_evir()."""


# ── the schema: derived, never hand-maintained ───────────────────────────────
def schema() -> dict:
    """Does:    derives the node schema from every dataclass reachable from the EvIR (nodes,
             resolved types, module, facts), with its RESOLVED type hints.
    When:    cached_schema in sidecar_index; and every codec entry point given no schema (encode,
             decode, validate_structure, seal, read_evir, schema_hash).
    Expects: nothing.
    Returns: `{kind_name: (cls, field names in dataclass order, type hints)}`. A field marked
             `metadata={"transient": True}` is left out of the field names.
    Mutates: nothing.
    Fails:   never quietly: a class whose hints cannot be resolved raises rather than decoding
             untyped.
    Errors:  EvirFormatError when `typing.get_type_hints` fails for a class, usually a field
             annotation naming a symbol its module does not import.

    Reflective on purpose: a new node kind serializes automatically, so there is no
    hand-written per-node schema to forget to update.
    """
    out = {}
    for m in _SCHEMA_MODULES:
        for nm in dir(m):
            c = getattr(m, nm)
            if dataclasses.is_dataclass(c) and isinstance(c, type):
                # TRANSIENT fields are skipped: a field marked
                # `metadata={"transient": True}` is a DERIVED CACHE stamped onto a
                # node after construction (e.g. ResolvedType.blit, the two-axis
                # blittability verdict). It is recomputable from the IR, carries no
                # identity, and must NOT reach the wire — serializing it would bloat
                # the sidecar and churn `schema_hash` for a value the reader would
                # discard anyway. Skipping keeps the hash IDENTICAL to before the
                # field existed, so no `.evir` sidecar is invalidated.
                fields = tuple(
                    f.name for f in dataclasses.fields(c) if not f.metadata.get("transient")
                )
                try:
                    hints = typing.get_type_hints(c)
                except Exception as e:
                    # NOT DEFENSIVE — LOUD. This used to swallow the failure and
                    # fall back to `hints = {}`, which does not mean "this node has
                    # no typed fields"; it means "we could not work out ANY of
                    # them". The codec then had no annotation to decode against and
                    # rebuilt every field as raw JSON, so `IrModule.classes` came
                    # back a list of lists and the first symptom was an
                    # AttributeError four frames away in a test.
                    #
                    # Adding one field whose annotation named an unimported symbol
                    # was enough to trigger it, and nothing reported the cause. A
                    # schema that cannot be computed must not be silently replaced
                    # by an empty one — this file feeds the memory-safety walk, and
                    # a mis-decoded tree is a lie told confidently.
                    raise EvirFormatError(
                        f"cannot resolve type hints for {c.__module__}.{c.__name__}: "
                        f"{type(e).__name__}: {e}. Every field of this node would "
                        f"decode untyped, so the schema is not usable. Usually a "
                        f"field annotation naming a symbol the defining module does "
                        f"not import."
                    ) from e
                out[c.__name__] = (c, fields, hints)
    return out


def _enum_shapes() -> "list[tuple[str, tuple[str, ...]]]":
    """Does:    lists every Enum reachable from the EvIR with its sorted member names.
    When:    schema_hash, which hashes each enum's MEMBER SET.
    Expects: nothing.
    Returns: `[(enum name, sorted member names)]`, sorted and without duplicates.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    DELIBERATELY NOT part of `schema()`. `_Codec` derives its stable kind ids from
    `sorted(sch)`, so putting a non-node into that dict would renumber every kind
    and invalidate the encoding itself rather than merely the hash.

    Why enums must be hashed at all: an enum is serialized BY NAME (`enc` writes
    `.name`, `dec` reads `t[atoms[v]]`), so the MEMBER SET is a wire contract. A
    removed or renamed member makes an old file undecodable — today that surfaces
    as `decode`'s catch-all reporting "malformed .evir body: 'NEWNAME'", which
    blames corruption for what is really a version skew.

    Sorted, not declaration-ordered, on purpose: serialization is by name, so a
    REORDER cannot affect decodability and must not invalidate ~590 files.
    """
    out = []
    for m in _SCHEMA_MODULES:
        for nm in dir(m):
            c = getattr(m, nm)
            if isinstance(c, type) and issubclass(c, enum.Enum) and c is not enum.Enum:
                out.append((c.__name__, tuple(sorted(c.__members__))))
    return sorted(set(out))


def _type_key(h: object) -> str:
    """Does:    gives a stable textual key for one resolved field type, naming each class by its
             bare name: `tuple[IrStmt, ...]`, never `tuple[compiler.evir.nodes.IrStmt, ...]`.
    When:    schema_hash, for each field's type.
    Expects: h: a resolved type hint, or None for a field with no hint.
    Returns: the hint's repr with every class repr and every dotted name cut to its last
             component.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    It used to be `repr(h)`, which carries the compiler's Python IMPORT PATH. Moving
    a schema class between modules changed the hash with no change to the wire
    shape, so every staged and published `.evir` was rejected (E9042) until it was
    re-staged — and the compiler stage restructure moves exactly those classes into
    `common/` (envzn-internals #370, measured in experiment E4). Where a class LIVES
    is not part of its shape; its name, its fields and their types are.

    Bare names are safe because they are unique across the schema: `schema()` keys
    every kind by `__name__` already, and `tests/test_evir_sidecar.py` fails if two
    schema classes or enums ever share one.
    """
    # `<class 'compiler.evir.nodes.IrStmt'>` → `IrStmt`; `<class 'int'>` → `int`.
    text = _CLASS_REPR.sub(lambda m: m.group(1).rsplit(".", 1)[-1], repr(h))
    # `typing.Optional[compiler.evir.nodes.IrExpr]` → `Optional[IrExpr]`.
    return _DOTTED_NAME.sub(lambda m: m.group(0).rsplit(".", 1)[-1], text)


# A class repr, and a dotted name inside a typing construct's repr.
_CLASS_REPR = re.compile(r"<class '([\w.]+)'>")
_DOTTED_NAME = re.compile(r"\b(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*")


def schema_hash(sch: dict | None = None) -> str:
    """Does:    hashes every node's (kind, field order, FIELD TYPES) plus every enum's MEMBER SET —
             THE FREEZE-KILLER, and the identity of the `.evir` format.
    When:    seal (the head seal's hash), read_evir and SidecarIndex.open (refusing a file from
             another schema), driver/sidecars._load_dep_sidecar,
             driver/build_staleness.schema_changed, and parse_head's message for a retired-format
             file.
    Expects: sch: the schema, or None to compute it.
    Returns: the first 16 hex digits of a SHA-256.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; EvirFormatError from schema() propagates.

    The old design gated the sidecar on an EvIR node-set FREEZE ("you cannot pin a
    format over a moving node set"). That is true only for a HAND-AUTHORED schema.
    Because this hash is DERIVED, any node added / removed / renamed / reordered /
    RE-TYPED changes it, and a `.evir` written under an older shape is HARD-REJECTED
    rather than silently misread. The node set may therefore keep moving.

    ── WHY TYPES AND ENUMS ARE IN THE HASH (added 2026-09-05) ────────────────────
    They were not, and the docstring claimed "re-typed" anyway. Measured: changing
    `MoveFact.reason` from `str` to `int` left the hash BYTE-IDENTICAL, and no enum
    appeared in `schema()` at all. That is not cosmetic — `_Codec.dec` dispatches
    ENTIRELY on the annotation, so a field's TYPE is exactly what decides how its
    bytes are read. It was the one input the hash ignored.

    It became load-bearing when `compiler_fp` was demoted to provenance
    (evir-sidecar-design.md §5.1): `schema_hash` is now the sole HARD gate on
    decodability, so it has to actually answer that question.
    """
    sch = sch or schema()
    parts = []
    for k, v in sorted(sch.items()):
        fields, hints = v[1], v[2]
        # field ORDER is the wire layout (positional arrays), so it is preserved
        # here; only the enum member set is sorted (§_enum_shapes).
        sig = ",".join(f"{f}:{_type_key(hints.get(f))}" for f in fields)
        parts.append(f"{k}:{sig}")
    for name, members in _enum_shapes():
        parts.append(f"enum {name}:{','.join(members)}")
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:16]


def compiler_fingerprint() -> str:
    """Does:    identifies the COMPILER that wrote a `.evir` by hashing its own source — the
             staleness guard.
    When:    driver/sidecar_writer.write_evir_sidecar (stamped into every sidecar it writes) and
             driver/sidecars._load_dep_sidecar; translate/adapters/evir.decode_evir; tests.
    Expects: nothing.
    Returns: the first 12 hex digits of a SHA-256 over every `*.py` under `compiler/` (relative
             path, then bytes, in sorted order), leaving out `.pre-` snapshot folders.
    Mutates: _FP_CACHE, set on the first call.
    Fails:   skips a file that cannot be read (an OSError, a race).
    Errors:  never.

    CONTENT-ADDRESSED, not git-addressed. The first cut derived this from
    `compiler_provenance()` (version + git commit + dirty), and that keyed on the WRONG
    THING — the git provenance of the compiler's FOLDER. `compiler-development/` is
    gitignored, so the DEV and PROD copies got DIFFERENT fingerprints even when their
    source was byte-identical, and a DEV build would reject a PROD-written sidecar it
    was perfectly able to read. Location is not behaviour.

    A fingerprint should identify what the compiler DOES. So it is the hash of the
    compiler's own source: same source ⇒ same fingerprint, wherever it lives; any
    compiler edit ⇒ new fingerprint ⇒ every stale `.evir` is rejected, which is exactly
    right, because a changed compiler may build a different IR.

    Deliberately carries NO build counter and NO timestamp: either would change the
    sidecar's bytes on EVERY build and destroy the determinism the seals, caching and
    content-addressing all rest on.

    Cached per process — the walk is ~165 files, and it is on the build's hot path.
    """
    global _FP_CACHE
    if _FP_CACHE is not None:
        return _FP_CACHE
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent  # compiler/
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root)
        # `compiler/<pkg>.pre-<tag>/` pre-edit snapshots are dead weight nothing
        # imports (bin/CLAUDE.md "Snapshot etiquette"). Hashing one would move the
        # fingerprint — invalidating every `.evir` — without moving BEHAVIOUR.
        if any(".pre-" in part for part in rel.parts):
            continue
        try:
            h.update(rel.as_posix().encode())
            h.update(f.read_bytes())
        except OSError:  # pragma: no cover — race
            continue
    _FP_CACHE = h.hexdigest()[:12]
    return _FP_CACHE


# ── annotation helpers ───────────────────────────────────────────────────────
def _unwrap_optional(t):
    """Does:    peels `X | None` (or `Optional[X]`) to X.
    When:    _decode_plan, _Codec._elem and _Codec._kv.
    Expects: t: a type annotation.
    Returns: X for a union of one type with None; None for a genuine multi-member union (the
             value is then self-identifying: every node encodes as [kind_id, …]); `t` itself when
             it is no union.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    origin = typing.get_origin(t)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(t) if a is not type(None)]
        return args[0] if len(args) == 1 else None
    return t


# What the codec derives from an annotation depends on the annotation alone, and the
# same few hundred annotations are asked about millions of times per kernel decode
# (2026-11-17, compiler-happy-path-performance-review.md finding 5). Each is derived
# once and remembered. An unhashable annotation is derived every time, as before.
_DECODE_PLAN: dict = {}
_ELEMENT_PLAN: dict = {}
_KEY_VALUE_PLAN: dict = {}


def _decode_plan(ann) -> "tuple":
    """Does:    gives `(t, origin)` for `dec`: the annotation with `| None` peeled, and its generic
             origin.
    When:    _Codec.dec, for every value it decodes against an annotation.
    Expects: ann: a type annotation, hashable or not.
    Returns: the pair; `(None, None)` for a multi-member union.
    Mutates: _DECODE_PLAN, remembering the pair for a hashable annotation; an unhashable one is
             derived again each time.
    Fails:   never.
    Errors:  never.
    """
    try:
        return _DECODE_PLAN[ann]
    except KeyError:
        pass
    except TypeError:
        t = _unwrap_optional(ann)
        return t, (typing.get_origin(t) if t is not None else None)
    t = _unwrap_optional(ann)
    plan = (t, typing.get_origin(t) if t is not None else None)
    _DECODE_PLAN[ann] = plan
    return plan


def _stable_key(x):
    """Does:    gives a canonical sort key over RAW (pre-encoding) values: the repr of the value's
             canonical form.
    When:    _Codec.enc, ordering set members and dict keys before it encodes them.
    Expects: x: any value the codec encodes.
    Returns: a string, the same for the same value in every process.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    MUST be applied BEFORE encoding, never after. Encoding a set member INTERNS its
    string into the atom table, so iterating a hash-ordered set interns atoms in a
    non-deterministic order and the ATOM TABLE ITSELF becomes non-deterministic —
    sorting the encoded output then sorts by a key that already varies. `repr` of an
    Enum member or a frozen dataclass is stable across processes; its *hash* is not
    (Enum.__hash__ is identity-based; str hashing is per-process randomized).

    `repr` alone was not enough (#76 Phase 4): a frozen dataclass that NESTS a
    set — a `MethodId` whose params are `ResolvedType`s carrying `adjectives`
    frozensets — reprs that set in hash order. So the key is the repr of a
    canonical form, with every set sorted by its members' own keys.
    """
    return repr(_canonical(x))


def _canonical(x):
    """Does:    rewrites a value into a canonical form with every set replaced by its members' keys
             in sorted order — the same value in every process.
    When:    _stable_key, and itself for nested values.
    Expects: x: any value.
    Returns: a set as `("set", sorted member keys)`; an Enum as its repr; a dataclass instance as
             `(class name, ((field, canonical value), …))`; a tuple or list as `(type name,
             canonical members)`; a dict as `("dict", sorted (key, value) reprs)`; anything else
             unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(x, (set, frozenset)):
        return ("set", tuple(sorted(repr(_canonical(m)) for m in x)))
    if isinstance(x, enum.Enum):
        return repr(x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (
            type(x).__name__,
            tuple((f.name, _canonical(getattr(x, f.name))) for f in dataclasses.fields(x)),
        )
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, tuple(_canonical(m) for m in x))
    if isinstance(x, dict):
        return (
            "dict",
            tuple(sorted((repr(_canonical(k)), repr(_canonical(v))) for k, v in x.items())),
        )
    return x


class _Codec:
    def __init__(self, sch: dict, span_base: "str | None" = None):
        """Does:    sets up a codec over one schema: stable kind ids from the sorted kind names, and
                 an empty atom table.
        When:    encode and decode, once per body; SidecarIndex.open, once per opened sidecar.
        Expects: sch: the schema from schema(). span_base: the directory an absolute `Span.file`
                 is written relative to, or None to write spans as they are (see `seal`).
        Returns: nothing.
        Mutates: self: sch, span_base, kinds, kind_id, atoms, _atom_ix.
        Fails:   never.
        Errors:  never.
        """
        self.sch = sch
        # The directory an absolute `Span.file` is written relative to (`span_base`),
        # or None to write spans as they are. See `seal`.
        self.span_base = span_base
        self.kinds = sorted(sch)  # stable kind ids
        self.kind_id = {k: i for i, k in enumerate(self.kinds)}
        self.atoms: list[str] = []
        self._atom_ix: dict[str, int] = {}

    def atom(self, s: str) -> int:
        """Does:    interns a string into the atom table.
        When:    _Codec.enc, for every string and every enum member name it writes.
        Expects: s: the string.
        Returns: its index in the atom table, the existing one when it was interned before.
        Mutates: self.atoms and self._atom_ix, when `s` is new.
        Fails:   never.
        Errors:  never.
        """
        i = self._atom_ix.get(s)
        if i is None:
            i = len(self.atoms)
            self._atom_ix[s] = i
            self.atoms.append(s)
        return i

    # ── encode ───────────────────────────────────────────────────────────────
    def enc(self, v, ann=None):
        """Does:    encodes one value to its dense JSON form: a node as a positional `[kind_id, f0,
                 f1, …]`, a string or enum as an atom index, a set, list or dict as a list.
        When:    encode, for the module tree and the facts block; and itself, for every nested
                 value.
        Expects: v: the value. ann: its declared annotation, or None; it gives a set, list or
                 dict the annotation of its elements.
        Returns: the JSON-ready value: None for None; a bool as itself; an int as itself, or as
                 text at 2^53 and beyond (a JSON number is an IEEE double); a float as the hex of
                 its IEEE-754 bits; a set's members and a dict's keys in `_stable_key` order.
        Mutates: the atom table, for every new string. A `Span` with an absolute file is written
                 relative to self.span_base; the node itself is not changed.
        Fails:   never quietly.
        Errors:  EvirFormatError for a value of a type the codec cannot encode; KeyError for a
                 dataclass whose kind is not in the schema.
        """
        if v is None:
            return None
        if _is_dataclass(v) and not isinstance(v, type):
            # The `.evir` is MODULE-RELATIVE: an absolute span file is written relative
            # to the module's source root as the span is encoded (`span_base`). A bare
            # name is left alone: it names no machine (gh #525).
            if (
                self.span_base is not None
                and type(v) is _nodes.Span
                and v.file
                and os.path.isabs(v.file)
            ):
                v = dataclasses.replace(v, file=os.path.relpath(v.file, self.span_base))
            kind = type(v).__name__
            _cls, fields, hints = self.sch[kind]
            # POSITIONAL: [kind_id, f0, f1, …]. Killing the repeated field-name keys
            # is what takes the kernel from ~59 B/node to ~18.
            return [self.kind_id[kind]] + [self.enc(getattr(v, f), hints.get(f)) for f in fields]
        if isinstance(v, enum.Enum):
            return self.atom(v.name)
        if isinstance(v, bool):  # before int — bool IS an int
            return v
        if isinstance(v, int):
            # WIDE-INT GUARDRAIL. A JSON number is an IEEE double (exact to 2^53). A
            # decimal128 coefficient is 113 BITS — as a number it is SILENTLY
            # DESTROYED, and decimal128's whole purpose with it.
            return str(v) if abs(v) >= _SAFE_INT else v
        if isinstance(v, float):
            # FLOAT GUARDRAIL. Raw IEEE-754 bits, not decimal text: exact by
            # construction for -0.0 / ±inf / nan / denormals / max-double, and the
            # reader needs no correctly-rounded parser. (Ryu is for EMIT, where C++
            # wants readable numerals — it is the wrong tool for a wire format.)
            return struct.pack(">d", v).hex()
        if isinstance(v, str):
            return self.atom(v)
        if isinstance(v, (frozenset, set)):
            # SET GUARDRAIL — canonical order, applied to the RAW members. See
            # _stable_key for why sorting after encoding is too late.
            el = self._elem(ann)
            return [self.enc(x, el) for x in sorted(v, key=_stable_key)]
        if isinstance(v, (list, tuple)):
            el = self._elem(ann)
            return [self.enc(x, el) for x in v]
        if isinstance(v, dict):
            ka, va = self._kv(ann)
            return [[self.enc(k, ka), self.enc(v[k], va)] for k in sorted(v, key=_stable_key)]
        raise EvirFormatError(f"unencodable value of type {type(v).__name__!r}")

    @staticmethod
    def _elem(ann):
        """Does:    finds the element annotation of a collection annotation.
        When:    _Codec.enc, for a set, list or tuple.
        Expects: ann: the collection's annotation, or None.
        Returns: the first type argument with `| None` peeled; None when there is none.
        Mutates: _ELEMENT_PLAN, remembering the answer for a hashable annotation.
        Fails:   never.
        Errors:  never.
        """
        try:
            return _ELEMENT_PLAN[ann]
        except (KeyError, TypeError):
            pass
        args = typing.get_args(_unwrap_optional(ann)) if ann is not None else ()
        element = _unwrap_optional(args[0]) if args else None
        try:
            _ELEMENT_PLAN[ann] = element
        except TypeError:
            pass
        return element

    @staticmethod
    def _kv(ann):
        """Does:    finds the key and value annotations of a mapping annotation.
        When:    _Codec.enc, for a dict.
        Expects: ann: the mapping's annotation, or None.
        Returns: `(key annotation, value annotation)` with `| None` peeled; `(None, None)` unless
                 the annotation has exactly two type arguments.
        Mutates: _KEY_VALUE_PLAN, remembering the answer for a hashable annotation.
        Fails:   never.
        Errors:  never.
        """
        try:
            return _KEY_VALUE_PLAN[ann]
        except (KeyError, TypeError):
            pass
        args = typing.get_args(_unwrap_optional(ann)) if ann is not None else ()
        plan = (
            (_unwrap_optional(args[0]), _unwrap_optional(args[1]))
            if len(args) == 2
            else (None, None)
        )
        try:
            _KEY_VALUE_PLAN[ann] = plan
        except TypeError:
            pass
        return plan

    # ── decode (type-directed off the resolved annotations) ───────────────────
    def dec(self, v, ann):
        """Does:    decodes one encoded value, directed by its declared annotation (the encoding
                 alone is ambiguous: a node and a `list[int]` are both int-lists).
        When:    decode; SidecarIndex, for every body, declaration and facts block it
                 materializes; and itself, for every nested value.
        Expects: v: the encoded value. ann: the declared annotation, or None.
        Returns: the decoded value: a node, an enum member, a bool, an int (a wide one read
                 back from text), a float from its exact bits, a string from the atom table, or a
                 set, frozenset, list, tuple or dict of decoded members. A fixed-length
                 heterogeneous tuple decodes slot by slot. None for None.
        Mutates: nothing.
        Fails:   returns `v` unchanged when the annotation says nothing about how to read it.
        Errors:  EvirFormatError for a non-bool in a bool slot, an atom index out of range, or a
                 node whose field count differs from the schema's; an IndexError, KeyError,
                 ValueError or TypeError from other corrupt input propagates (decode wraps it).
        """
        if v is None:
            return None
        t, origin = _decode_plan(ann) if ann is not None else (None, None)

        if isinstance(v, list) and v and isinstance(v[0], int) and self._is_node(t):
            return self._dec_node(v)
        if t is not None and isinstance(t, type) and issubclass(t, enum.Enum):
            return t[self.atoms[v]]
        if t is bool:
            # REJECT, do not COERCE. `bool(v)` accepted anything truthy, so a
            # corrupt slot was LAUNDERED INTO `True` before validation could
            # see it — `bool("NOT-A-BOOL") is True`. Found 2026-09-05 while
            # writing T4's negative case, which is the argument for negative
            # cases: the positive path had been green throughout.
            #
            # This is the trust boundary. A file's claim is checked here, never
            # normalised. (`int` needs no equivalent: its non-str fallthrough
            # returns the value unchanged, so a float in an int slot survives to
            # `_type_ok` and is caught there.)
            if not isinstance(v, bool):
                raise EvirFormatError(
                    f"bool slot holds {type(v).__name__} {v!r} — the body is corrupt"
                )
            return v
        if t is int:
            return int(v) if isinstance(v, str) else v  # wide int came as text
        if t is float:
            return struct.unpack(">d", bytes.fromhex(v))[0]  # exact bits back
        if t is str:
            try:
                return self.atoms[v]
            except (IndexError, TypeError):
                raise EvirFormatError(
                    f"atom index {v!r} out of range (table has {len(self.atoms)}) — "
                    f"the body is corrupt"
                ) from None
        if origin in (frozenset, set):
            el = (typing.get_args(t) or (None,))[0]
            ctor = frozenset if origin is frozenset else set
            return ctor(self.dec(x, el) for x in v)
        if origin in (list, tuple):
            args = typing.get_args(t)
            # A FIXED-LENGTH HETEROGENEOUS TUPLE decodes POSITIONALLY.
            #
            # `tuple[X, ...]` (homogeneous, what the IR uses nearly everywhere)
            # has args == (X, Ellipsis) and every slot is an X. `tuple[A, B, C]`
            # does NOT: each slot has its own annotation. Applying args[0] to
            # every position — which this did — is silent corruption, because
            # ENCODING is value-directed and succeeds while DECODING is
            # annotation-directed and returns the wrong type with no error.
            #
            # Measured on `facts.moves: Mapping[tuple[MethodId, int, str], ...]`:
            # the key `(mid, 3, "myVar")` round-tripped as `(mid, 3, 3)` — the
            # `str` slot came back as an atom INDEX. The defect has been latent
            # since the field was declared and is inert only because
            # `facts_build` returns `{}`; §4 of the sidecar design fills it.
            if origin is tuple and args and args[-1] is not Ellipsis and len(args) == len(v):
                return tuple(self.dec(x, a) for x, a in zip(v, args))
            el = args[0] if args else None
            out = [self.dec(x, el) for x in v]
            return tuple(out) if origin is tuple else out
        if origin is dict or (origin is not None and "Mapping" in str(origin)):
            args = typing.get_args(t)
            ka, va = (args[0], args[1]) if len(args) == 2 else (None, None)
            return {self.dec(k, ka): self.dec(val, va) for k, val in v}
        if isinstance(v, list) and v and isinstance(v[0], int):
            return self._dec_node(v)  # a genuine union slot
        return v

    def _is_node(self, t) -> bool:
        """Does:    tests whether an annotation names a schema node class.
        When:    _Codec.dec, before it reads an int-list as a node.
        Expects: t: the peeled annotation, or None.
        Returns: True for a class whose name is a schema kind; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return isinstance(t, type) and t.__name__ in self.sch

    def _dec_node(self, v):
        """Does:    builds one node from its positional encoding.
        When:    _Codec.dec, for a node slot and for a self-identifying union slot.
        Expects: v: `[kind_id, f0, f1, …]`.
        Returns: an instance of the kind's class, each field decoded against its type hint.
        Mutates: nothing.
        Fails:   never quietly.
        Errors:  EvirFormatError when the encoded field count differs from the schema's; an
                 IndexError for an unknown kind id, or an error from the node's own constructor,
                 propagates.
        """
        kind = self.kinds[v[0]]
        cls, fields, hints = self.sch[kind]
        if len(v) - 1 != len(fields):
            raise EvirFormatError(
                f"{kind}: {len(v) - 1} encoded fields, schema declares {len(fields)}"
            )
        return cls(**{f: self.dec(v[i + 1], hints.get(f)) for i, f in enumerate(fields)})


# ── body ─────────────────────────────────────────────────────────────────────
def encode(
    root: _module.IrModule,
    sch: dict | None = None,
    facts: "_facts.AnalysisFacts | None" = None,
    span_base: "str | None" = None,
) -> bytes:
    """Does:    encodes an IrModule and its AnalysisFacts to the dense positional body: ONE minified
             JSON line, `{"atoms", "tree", "facts"}`.
    When:    seal, for every `.evir` written; tests.
    Expects: root: the module's IrModule. sch: the schema, or None to compute it. facts: the
             AnalysisFacts, or None for an empty block. span_base: the directory the module's
             absolute span files are written relative to, or None to write them as they are; the
             facts' paths are never rewritten.
    Returns: the body as UTF-8 bytes.
    Mutates: nothing; `root` and `facts` are read only.
    Fails:   never quietly.
    Errors:  none of its own; EvirFormatError from _Codec.enc propagates for a value it cannot
             encode.

    The WHOLE tree, unfiltered. Filtering here is a CORRECTNESS HAZARD, not an
    optimization: of the 231 TypeIds the kernel references, 17 are unresolvable from
    `.headers` (LinkedListNode, RBNode, RawThread, Xoshiro256, …) because `.headers`
    MENTIONS internal types but never DECLARES them. A selective dump would ship
    LinkedList's body WITHOUT LinkedListNode's declaration — an unlowerable body at
    the consumer. `evir.root` already carries every declaration, so dumping it whole
    IS the fix.
    """
    sch = sch or schema()
    # `span_base` relativizes the MODULE's spans only, as `normalize_spans` did; the
    # facts were never normalized and are written as they are.
    c = _Codec(sch, span_base)
    tree = c.enc(root, _module.IrModule)
    c.span_base = None
    # AnalysisFacts travels TOO. It is empty today (facts_build returns {}), which is
    # exactly why its absence went unnoticed — but Step 3 needs it: `instantiations`
    # seeds the monomorphizer and `guarantors` feeds the lifetime walk. Adding the slot
    # now is FREE (nothing to migrate); adding it later is a schema_hash break that
    # invalidates every artifact in existence.
    facts_tree = c.enc(facts if facts is not None else _facts.AnalysisFacts(), _facts.AnalysisFacts)
    return json.dumps(
        {"atoms": c.atoms, "tree": tree, "facts": facts_tree},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def decode(body: bytes, sch: dict | None = None) -> "tuple[_module.IrModule, _facts.AnalysisFacts]":
    """Does:    decodes a body back to its IrModule and AnalysisFacts — the inverse of encode().
    When:    read_evir; SidecarIndex.open, for the once-per-artifact structural validation;
             tests.
    Expects: body: the uncompressed body bytes. sch: the schema, or None to compute it.
    Returns: `(IrModule, AnalysisFacts)`; an empty AnalysisFacts when the body carries none.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  EvirFormatError for a malformed body; any other error while decoding is wrapped in
             one.
    """
    sch = sch or schema()
    try:
        blob = json.loads(body.decode("utf-8"))
        c = _Codec(sch)
        c.atoms = list(blob["atoms"])
        mod = c.dec(blob["tree"], _module.IrModule)
        fct = c.dec(blob.get("facts"), _facts.AnalysisFacts) or _facts.AnalysisFacts()
        return mod, fct
    except EvirFormatError:
        raise
    except Exception as exc:
        raise EvirFormatError(f"malformed .evir body: {exc}") from exc


# ── Tier-0 seals ─────────────────────────────────────────────────────────────
def _digest(schema_h: str, compiler_fp: str, body: bytes, module_name: str) -> str:
    """Does:    computes the seal digest over the domain, the schema hash, the compiler fingerprint,
             the MODULE NAME and the body.
    When:    seal, writing both seals; read_evir and SidecarIndex.open, verifying them.
    Expects: schema_h: the schema hash. compiler_fp: the compiler fingerprint. body: the body
             bytes as written (compressed). module_name: the module the seal names.
    Returns: the full SHA-256 hex digest.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The module name is bound too (#76 Phase 4): left outside the digest, a
    sidecar renamed in its head seal verified clean as another module's.
    """
    h = hashlib.sha256()
    h.update(_DOMAIN)
    h.update(schema_h.encode())
    h.update(compiler_fp.encode())
    h.update(module_name.encode())
    h.update(b"\0")
    h.update(body)
    return h.hexdigest()


def _type_ok(v, ann) -> bool:
    """Does:    tests whether a value conforms to its DECLARED annotation (runtime slot
             conformance).
    When:    validate_structure, for every field of every node; and itself, for union arms and
             members.
    Expects: v: the decoded value. ann: its annotation, or None.
    Returns: True when it conforms, or when the annotation is None, Any, not a class, or a
             generic this check does not read; False otherwise. A union accepts any arm; a
             collection checks its members (a fixed-length tuple slot by slot, as `dec` reads
             it); a mapping checks only that it is a dict; an int is accepted as a float.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if ann is None:
        return True
    origin = typing.get_origin(ann)
    if origin is typing.Union or origin is types.UnionType:
        args = typing.get_args(ann)
        if v is None:
            return type(None) in args
        return any(_type_ok(v, a) for a in args if a is not type(None))
    if origin in (tuple, list, set, frozenset):
        if not isinstance(v, (tuple, list, set, frozenset)):
            return False
        args = typing.get_args(ann)
        # Same positional rule as `dec` — and it must match, or validation
        # REJECTS values the codec decodes correctly. Measured before the fix:
        # `_type_ok((mid, 3, "x"), tuple[MethodId, int, str])` returned False for
        # a CORRECT value, which is why extending validation to `facts` (T4) had
        # to wait on this one.
        if origin is tuple and args and args[-1] is not Ellipsis and len(args) == len(v):
            return all(_type_ok(x, a) for x, a in zip(v, args))
        el = (args or (None,))[0]
        return all(_type_ok(x, el) for x in v)
    if origin is dict or (origin is not None and "Mapping" in str(origin)):
        return isinstance(v, dict)
    if origin is not None:
        return True  # Ellipsis / exotic generic — skip
    if ann is typing.Any or not isinstance(ann, type):
        return True
    if ann is float and isinstance(v, int):  # int is an acceptable float
        return True
    return isinstance(v, ann)


def _owned_declaration_ids(root, module_name: str):
    """Does:    yields every declaration a module's `.evir` holds, with the module its id must
             carry.
    When:    validate_structure and assert_own_declarations_only — both provenance checks walk
             this one list, so neither can skip a kind of declaration the other sees.
    Expects: root: the IrModule. module_name: the module the `.evir` is for.
    Returns: a generator of `(TypeId, expected module)`: this module for each top-level class,
             interface, struct, enum, group and namespace and each declaration nested inside one
             (a class's PRIVATE ENUM/STRUCT, a struct's GROUP/ENUM); the FOREIGN marker for a
             FOREIGN_TYPE BIND, which names a C/C++ type no Envzn module declares.
    Mutates: nothing.
    Fails:   skips a declaration that has no `id`, but still walks its nested types.
    Errors:  never.
    """
    from compiler.common.resolved_type import FOREIGN_MODULE

    def walk(decls):
        """Does:    yields each declaration's id with this module, then the ids of its nested types.
        When:    _owned_declaration_ids, for each declaration group; and itself, for nested
                 types.
        Expects: decls: a sequence of declarations, or None.
        Returns: a generator of `(TypeId, module_name)`.
        Mutates: nothing.
        Fails:   skips a declaration with no `id`; yields nothing for None.
        Errors:  never.
        """
        for d in decls or ():
            tid = getattr(d, "id", None)
            if tid is not None:
                yield tid, module_name
            yield from walk(getattr(d, "nested_types", None))

    for group in (
        root.classes,
        root.interfaces,
        root.structs,
        root.enums,
        root.groups,
        root.namespaces,
    ):
        yield from walk(group)
    for ftb in getattr(root, "foreign_type_binds", None) or ():
        yield ftb.id, FOREIGN_MODULE


def validate_structure(
    root: _module.IrModule,
    module_name: str,
    sch: dict | None = None,
    facts: "_facts.AnalysisFacts | None" = None,
) -> None:
    """Does:    checks a decoded module and its facts for structural sanity: THE TRUST BOUNDARY —
             the reason Step 2 is not just `json.loads`.
    When:    read_evir, after the seals; SidecarIndex.open, once per artifact (a PASS is cached).
    Expects: root: the decoded IrModule. module_name: the module the seal names. sch: the schema,
             or None to compute it. facts: the decoded AnalysisFacts, or None to skip them.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  EvirFormatError naming the first ten problems found when a field does not conform to
             its annotation, a node's kind is unknown, the root claims `is_dep`, or a declaration
             claims a module other than its own.

    Today every IR node is built by `build_ir` from an ALREADY-ANALYZED, known-legal
    AST — which is exactly why build_ir "makes no legality decisions". A reader
    constructs IR nodes DIRECTLY FROM A FILE, bypassing parse AND analyze. Every
    invariant the rest of the compiler currently gets for free becomes ASSERTED BY A
    FILE rather than proven. That is a strictly larger hole than `.headers`, which at
    least goes through the parser.

    The seals (§read_evir) prove the bytes are the bytes the writer wrote. They prove
    NOTHING about whether those bytes describe a sane IR — a well-sealed file can still
    be structurally garbage, and this artifact feeds the MEMORY-SAFETY WALK. A body that
    decodes to something subtly wrong would not crash; it would quietly hand the walk a
    lie. So:

    1. SLOT CONFORMANCE. The decoder is type-directed, but a UNION slot (`IrExpr` /
       `IrStmt`) is self-identifying by kind-id — so a file can claim an `IrReturn` (a
       STATEMENT) sits where an `IrExpr` is required, and the decoder will construct it
       without complaint. Every field is checked against its declared annotation.
    2. PROVENANCE. Every declaration must belong to the module the seal names. A `.evir`
       that re-exports a dependency's declarations is malformed — the same invariant the
       writer enforces (assert_own_declarations_only), checked again on the way IN,
       because a reader must never trust a producer it cannot see.
    3. ROOT SHAPE. A module's own `.evir` is its ROOT (`is_dep=False`); a file claiming
       otherwise is not what it says it is.
    """
    sch = sch or schema()
    problems: list[str] = []

    def check(o, path: str):
        """Does:    checks one value and everything under it for slot conformance.
        When:    validate_structure, for the root and the facts; and itself, for every field,
                 member, key and value.
        Expects: o: the value. path: its readable location (`root.classes[0].methods`).
        Returns: nothing.
        Mutates: problems, the enclosing function's list, with one line per defect found.
        Fails:   stops at once when twenty problems are already recorded (a useful prefix, not a
                 flood); stops descending at a node of an unknown kind.
        Errors:  never.
        """
        if len(problems) >= 20:  # report a useful prefix, not a flood
            return
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            kind = type(o).__name__
            entry = sch.get(kind)
            if entry is None:
                problems.append(f"{path}: unknown node kind {kind!r}")
                return
            _cls, _fields, hints = entry
            for f in dataclasses.fields(o):
                v = getattr(o, f.name, None)
                ann = hints.get(f.name)
                if not _type_ok(v, ann):
                    problems.append(
                        f"{path}.{f.name}: declared {ann!r}, got "
                        f"{type(v).__name__} — a node in the wrong slot"
                    )
                check(v, f"{path}.{f.name}")
        elif isinstance(o, (list, tuple, set, frozenset)):
            for i, x in enumerate(o):
                check(x, f"{path}[{i}]")
        elif isinstance(o, dict):
            for k, v in o.items():
                check(k, f"{path}.<key>")
                check(v, f"{path}[{k!r}]")

    check(root, "root")

    # ── THE FACTS BLOCK CROSSES THE SAME BOUNDARY (added 2026-09-05) ──────────
    # `read_evir` validated `mod` and returned `fct` UNTOUCHED. Harmless only
    # while facts were empty — `facts_build` returns `{}` — but §4 of the sidecar
    # design fills them, and §3.1's tier model makes `contract(mid)` the
    # MOST-TAKEN path. The fastest path would have been the one with no
    # conformance check at all.
    #
    # This could not be turned on before the positional-tuple fix above: `_type_ok`
    # shared `dec`'s args[0]-for-every-slot defect, so it REJECTED correct
    # `Mapping[tuple[MethodId, int, str], MoveFact]` values.
    if facts is not None:
        check(facts, "facts")

    if getattr(root, "is_dep", False):
        problems.append("root.is_dep is True — a module's own .evir must be its ROOT")

    for tid, want in _owned_declaration_ids(root, module_name):
        if tid.module is not None and tid.module != want:
            problems.append(
                f"declaration {tid.name!r} claims module {tid.module!r}, "
                f"but in {module_name}.evir it must be {want!r}"
            )

    if problems:
        raise EvirFormatError(
            f"{module_name}.evir FAILED STRUCTURAL VALIDATION "
            f"({len(problems)} problem(s)) — the seals proved the bytes are intact, but "
            f"the IR they describe is not sane, and this file feeds the memory-safety "
            f"walk:\n  " + "\n  ".join(problems[:10])
        )


def normalize_spans(root: _module.IrModule) -> _module.IrModule:
    """Does:    returns the module with every absolute `Span.file` rewritten relative to
             span_base(root); a relative (bare) span file is left as it is.
    When:    roundtrip_check, building the tree the written file must reproduce; tests. The
             writer itself no longer calls it: `encode` relativizes spans as it writes them.
    Expects: root: the IrModule.
    Returns: a rewritten copy; `root` itself when span_base finds no absolute file.
    Mutates: nothing; `root` is not changed.
    Fails:   returns the tree unchanged when there is no base.
    Errors:  never.

    `Span.file` carries an ABSOLUTE path — correct for the `#line` directives in emitted
    C++, which is a local build artifact. It is WRONG for a `.evir`, which is a
    DISTRIBUTED INTERFACE artifact. Left alone it embeds 125 paths like
    `/Users/<dev>/Developer/Envzn/kernel/src/Array.ev` into the kernel's
    sidecar, which breaks three things at once:

      * REPRODUCIBILITY ACROSS MACHINES is false — two developers building the same
        commit produce different bytes, so the digest, content-addressing and caching are
        all machine-specific. (Determinism held only *on one machine*; that is not the
        property we claimed.)
      * PORTABILITY — a `.evir` shipped in an epm package carries the publisher's
        filesystem layout, which is meaningless on the consumer's machine.
      * INFORMATION LEAK — the artifact embeds the developer's home directory.

    The prefix is DERIVED, not configured: `span_base`, the common ancestor directory of the
    module's own source files, read off its top-level declarations (2026-11-17). Until then
    it was the ancestor of EVERY span in the tree, found by walking it, and that broke
    silently for every module but the kernel: a kernel template's body carries a BARE file
    name (`Array.ev`, gh #525), the mix of relative and absolute paths made
    `os.path.commonpath` raise, and the function returned the tree unchanged, so every
    module's `.evir` shipped the developer's absolute paths. A relative (bare) span file is
    now left as it is; it names no machine. That needs no external knowledge, is
    deterministic, and preserves the module's internal structure (`src/JsonReader.ev` stays
    `src/JsonReader.ev`) while the machine-specific head is gone.

    CONSEQUENCE, stated plainly: the round-trip identity is
    `decode(encode(normalize(x))) == normalize(x)`, NOT `== x`. The `.evir` is a
    normalized VIEW of the IR, not a byte-image of it. Emit is untouched — it still reads
    absolute spans from the in-memory IR.
    """
    base = span_base(root)
    if base is None:
        return root

    def rewrite(o):
        """Does:    copies one value with every absolute span file made relative to the base.
        When:    normalize_spans, for the root; and itself, for every field and member.
        Expects: o: any value in the tree.
        Returns: a Span with a relative file (or the Span itself when its file is empty or
                 relative); a dataclass, tuple, list, set or dict rebuilt from rewritten parts;
                 anything else unchanged. A dict's keys are kept as they are.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(o, _nodes.Span):
            if not o.file or not os.path.isabs(o.file):
                return o
            return dataclasses.replace(o, file=os.path.relpath(o.file, base))
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.replace(
                o, **{f.name: rewrite(getattr(o, f.name)) for f in dataclasses.fields(o)}
            )
        if isinstance(o, tuple):
            return tuple(rewrite(x) for x in o)
        if isinstance(o, list):
            return [rewrite(x) for x in o]
        if isinstance(o, (set, frozenset)):
            return type(o)(rewrite(x) for x in o)
        if isinstance(o, dict):
            return {k: rewrite(v) for k, v in o.items()}
        return o

    return rewrite(root)
    # DEAD-CANDIDATE 2026-11-17 — the whole-tree `collect` walk that found the base, and
    # the rewrite that gave up on a mix of relative and absolute paths (see docstring).
    # Replaced by `span_base`. Remove after a clean full-suite run.
    #     files = set()
    #
    #     def collect(o):
    #         if isinstance(o, _nodes.Span):
    #             if o.file:
    #                 files.add(o.file)
    #             return
    #         if dataclasses.is_dataclass(o) and not isinstance(o, type):
    #             for f in dataclasses.fields(o):
    #                 collect(getattr(o, f.name, None))
    #         elif isinstance(o, (list, tuple, set, frozenset)):
    #             for x in o:
    #                 collect(x)
    #         elif isinstance(o, dict):
    #             for k, v in o.items():
    #                 collect(k)
    #                 collect(v)
    #
    #     collect(root)
    #     if not files:
    #         return root
    #     import os
    #     try:
    #         base = os.path.commonpath([os.path.dirname(f) or "." for f in files])
    #     except ValueError:                       # mixed absolute/relative — leave them alone
    #         return root
    #
    #     def rewrite(o):
    #         if isinstance(o, _nodes.Span):
    #             if not o.file:
    #                 return o
    #             try:
    #                 rel = os.path.relpath(o.file, base)
    #             except ValueError:               # pragma: no cover — different drive (win)
    #                 return o
    #             return dataclasses.replace(o, file=rel)
    #         if dataclasses.is_dataclass(o) and not isinstance(o, type):
    #             return dataclasses.replace(
    #                 o, **{f.name: rewrite(getattr(o, f.name))
    #                       for f in dataclasses.fields(o)})
    #         if isinstance(o, tuple):
    #             return tuple(rewrite(x) for x in o)
    #         if isinstance(o, list):
    #             return [rewrite(x) for x in o]
    #         if isinstance(o, (set, frozenset)):
    #             return type(o)(rewrite(x) for x in o)
    #         if isinstance(o, dict):
    #             return {k: rewrite(v) for k, v in o.items()}
    #         return o
    #
    #     return rewrite(root)


def span_base(root: _module.IrModule) -> "str | None":
    """Does:    finds the directory a module's `.evir` spans are written relative to: the common
             ancestor of the directories of the module's own source files.
    When:    seal, before it encodes the tree; normalize_spans.
    Expects: root: the IrModule.
    Returns: the directory, read off the absolute span files of the TOP-LEVEL declarations (and
             `main` / `thread_entry`) and their direct methods, fields, extra INITs, operators
             and INIT; when none of those names a file, read off every absolute span file in the
             tree; None when there are none at all.
    Mutates: nothing.
    Fails:   answers None when no absolute span file exists.
    Errors:  never.

    The same rule `headers_writer._source_base`, `builder._module_source_base` and
    `facts_build._module_relative` apply to the paths they publish. It reads a few
    hundred declarations, not the tree: every source file declares at least one, so
    their files are the module's absolute span files (experiment S1b, 2026-11-17: equal
    on the kernel and seven modules).
    """
    files: set = set()

    def note(node) -> None:
        """Does:    records a node's span file when it is absolute.
        When:    span_base, for each declaration and each of its direct members.
        Expects: node: any declaration or member, or None.
        Returns: nothing.
        Mutates: files, the enclosing function's set.
        Fails:   does nothing for a node with no Span, an empty file, or a relative file.
        Errors:  never.
        """
        span = getattr(node, "span", None)
        if isinstance(span, _nodes.Span) and span.file and os.path.isabs(span.file):
            files.add(span.file)

    declarations = [
        declaration
        for list_name in (
            "classes",
            "namespaces",
            "interfaces",
            "structs",
            "unions",
            "enums",
            "groups",
            "conversions",
            "foreign_binds",
            "foreign_constants",
            "foreign_type_binds",
        )
        for declaration in (getattr(root, list_name, None) or ())
    ]
    declarations += [
        d
        for d in (getattr(root, "main", None), getattr(root, "thread_entry", None))
        if d is not None
    ]
    for declaration in declarations:
        note(declaration)
        # Its direct members too: a declaration synthesized without a span of its own
        # still has members that name the file.
        for member_list in ("methods", "fields", "extra_inits", "operators"):
            for member in getattr(declaration, member_list, None) or ():
                note(member)
        note(getattr(declaration, "init", None))
    if not files:
        # Nothing at the top names a file. Rather than ship whatever absolute paths the
        # bodies hold, find them the slow way: every absolute span file in the tree.
        files = _absolute_span_files(root)
    if not files:
        return None
    return os.path.commonpath([os.path.dirname(f) for f in files])


def _absolute_span_files(root) -> set:
    """Does:    collects every absolute `Span.file` in a tree. The slow path of `span_base`.
    When:    span_base, when no top-level declaration names a file.
    Expects: root: any value; normally the IrModule.
    Returns: the set of absolute file paths; empty when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    found: set = set()
    stack = [root]
    while stack:
        o = stack.pop()
        if isinstance(o, _nodes.Span):
            if o.file and os.path.isabs(o.file):
                found.add(o.file)
            continue
        if _is_dataclass(o) and not isinstance(o, type):
            stack.extend(getattr(o, f.name, None) for f in dataclasses.fields(o))
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
    return found


def assert_own_declarations_only(root: _module.IrModule, module_name: str) -> None:
    """Does:    enforces THE PROVENANCE INVARIANT — a module's `.evir` carries its DECLARED source,
             and nothing else.
    When:    seal, before anything is encoded; tests.
    Expects: root: the IrModule about to be written. module_name: the module it is for.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never quietly; it fails CLOSED on a blank module (#76 Phase 4), which is not
             "probably mine" but the one value that proves nothing.
    Errors:  EvirFormatError when a declaration's TypeId has a BLANK module (E9061 in
             verify/type_id_modules.py names it in a real build; this guard keeps the
             artifact from being written if that check is bypassed), and when a declaration
             claims another module's.

    Imported dep bodies belong in `evir.deps`, imported dep-internal type declarations
    in `evir.types` (the TypeUniverse) — NEITHER is serialized. Derived code
    (monomorphized specializations, inlined splices) is an EMIT product and belongs in
    the `.o`, never in an interface artifact. So a `.evir` must never re-export a
    dependency's declarations: `Json.evir` describes Json, not the kernel.

    Today that holds by CONTAINMENT (build_ir keeps `root` and `deps` apart, and only
    `root` is written). This turns the convention into a CHECKED INVARIANT, because the
    moment the Step-2 reader starts overlaying dep bodies in memory, one careless splice
    into `root` would silently poison every subsequent `.evir` — and a poisoned sidecar
    feeds the memory-safety walk.

    Enforceable only because `TypeId.module` is now populated. It was `None` everywhere
    until 2026-07-13, which made TypeId's own promise ("two same-named types from
    different modules never collide") false.
    """
    foreign, blank = [], []
    for tid, want in _owned_declaration_ids(root, module_name):
        # FAIL CLOSED on a blank module (#76 Phase 4): it is not "probably mine" —
        # it is the one value that proves nothing. It is a different defect from a
        # re-export, so it gets its own message: E9061 (verify/type_id_modules.py)
        # names the node in a real build, and this guard keeps the artifact from
        # being written if that check is ever bypassed.
        if tid.module is None:
            blank.append(tid.name)
        elif tid.module != want:
            foreign.append(f"{tid.name} (claims {tid.module}, must be {want})")
    if blank:
        raise EvirFormatError(
            f"{module_name}.evir would carry {len(blank)} declaration(s) with a BLANK "
            f"module: {', '.join(blank[:5])}. A module is never blank — the TypeId-module "
            f"check in verify/type_id_modules.py reports where it was minted."
        )
    if foreign:
        raise EvirFormatError(
            f"{module_name}.evir would carry {len(foreign)} declaration(s) it does not own: "
            f"{', '.join(foreign[:5])}. A module's .evir carries its own declared source "
            f"ONLY — dependency bodies belong in evir.deps and dep-internal types in the "
            f"TypeUniverse, neither of which is serialized. Something spliced a dep "
            f"declaration into evir.root."
        )


def seal(
    root: _module.IrModule,
    module_name: str,
    compiler_fp: str,
    sch: dict | None = None,
    facts: "_facts.AnalysisFacts | None" = None,
) -> bytes:
    """Does:    builds the full three-line artifact: HEAD SEAL / body / TAIL SEAL.
    When:    write_evir; tests.
    Expects: root: the module's verified IrModule. module_name: its module. compiler_fp:
             compiler_fingerprint(). sch: the schema, or None to compute it. facts: the module's
             AnalysisFacts, or None for an empty block.
    Returns: the artifact bytes, ending in a newline. The body is zlib-compressed JSON with its
             span files relative to span_base(root); the head carries `enc=zlib` and
             `ir=<ir_fp>`.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  none of its own; EvirFormatError from assert_own_declarations_only (a declaration
             this module does not own, or with a blank module) and from encode propagates.

        EVIR <module> <schema_hash> <compiler_fp> <len> <sha256>
        {"atoms":[…],"tree":[…]}
        EVIR-END <len> <sha256>

    The body is EXACTLY ONE LINE, so "first line" and "last line" are unambiguous and
    the seals are locatable without parsing. BOTH ends carry the same digest and
    length, so an editor must find AND FIX BOTH: an edited byte fails the digest at
    both ends, a truncation loses the tail, an append breaks the length, and a splice
    makes the two seals disagree.

    HONEST LIMIT: this is TAMPER-EVIDENT, not tamper-proof. A forger has the compiler
    and can recompute anything it computes; only a key they lack (Tier-1 Ed25519,
    once `.evir` ships prebuilt) defends against that. It fully covers the REAL
    threat — corruption, truncation, staleness, casual hand-editing.

    Tier-1 slot: an optional trailing `sig=<base64>` on the head seal. The SIGNED BYTE
    RANGE is fixed NOW — head-seal-without-sig ‖ "\\n" ‖ body ‖ "\\n" ‖ tail-seal — so
    adding a signature later is additive, not a format break.
    """
    sch = sch or schema()
    assert_own_declarations_only(root, module_name)  # the provenance invariant
    # Machine-specific paths are stripped AS THE TREE IS WRITTEN: `encode` writes each
    # absolute span file relative to `span_base`. Until 2026-11-17 a separate
    # `normalize_spans` walked the tree to find the base and then rebuilt the whole tree
    # to rewrite it (8.9 s of a 79 s kernel build), before `encode` walked it a third time.
    plain = encode(root, sch, facts, span_base=span_base(root))
    # COMPRESS-THEN-SEAL. The seal covers the COMPRESSED bytes so a reader
    # authenticates before it inflates — a decompression bomb is a cheap, real
    # attack on an importer, and checking the seal first neutralises it.
    #
    # RAW ZLIB, NOT GZIP. Measured: `gzip.compress` embeds an mtime at header
    # bytes 4-7, so identical source produced a DIFFERENT digest on every build —
    # which would break reproducible builds, the validate-once cache key,
    # `.evir`-as-freshness-input and translate's banked corpus hash. `gzip(mtime=0)`
    # also works, but raw zlib is deterministic BY CONSTRUCTION: there is no header
    # field that can carry a timestamp, so it cannot regress.
    # Cost: 4.41 MB -> 453 KB (9.7x), ~6 ms inflate against json.loads' ~100 ms.
    body = zlib.compress(plain, _ZLIB_LEVEL)
    sh = schema_hash(sch)
    d = _digest(sh, compiler_fp, body, module_name)
    head = (
        f"{_MAGIC} {module_name} {sh} {compiler_fp} "
        f"{len(body)} {d} enc={_ENC} ir={ir_fingerprint_cached()}"
    )
    tail = f"{_END} {len(body)} {d}"
    return b"\n".join([head.encode(), body, tail.encode()]) + b"\n"


def write_evir(
    root: _module.IrModule,
    path: Path,
    module_name: str,
    compiler_fp: str,
    facts: "_facts.AnalysisFacts | None" = None,
) -> None:
    """Does:    writes `<Module>.evir`.
    When:    driver/sidecar_writer.write_evir_sidecar, ONLY after run_verify() returns clean, so
             a `.evir` is a CERTIFICATE: it can never describe a program that failed the
             memory-safety floor; tests.
    Expects: root: the verified IrModule. path: where to write. module_name: the module.
             compiler_fp: compiler_fingerprint(). facts: the module's AnalysisFacts, or None.
    Returns: nothing.
    Mutates: the file at `path`, replaced with the sealed artifact.
    Fails:   never quietly.
    Errors:  none of its own; EvirFormatError from seal and an OSError from the write propagate.
    """
    Path(path).write_bytes(seal(root, module_name, compiler_fp, facts=facts))


@dataclasses.dataclass(frozen=True)
class SealHeader:
    """The head seal's fields, BY NAME.

    `compiler_fp` lives at positional index 3 and `body_len` at 4. Every caller
    that wanted one of them was writing `head.split()[3]` — the field order
    duplicated into each reader, so adding or reordering a seal field would move
    a value under callers that keep parsing happily and get the wrong string.
    Naming them here means the layout is stated once, where it is written."""

    module: str
    schema_hash: str
    compiler_fp: str
    body_len: int
    digest: str
    enc: str | None = None
    # `ir=` — the narrow stamping fingerprint (design §5.1). ABSENT on artifacts
    # written before it existed, which is why the reader falls back to the
    # `compiler_fp` check rather than trusting an unstamped file.
    ir_fp: str | None = None


def parse_head(head: bytes, path: object = "<bytes>") -> SealHeader:
    """Does:    parses a head seal into a SealHeader. The ONE place that knows the field order.
    When:    split_sealed, read_evir, read_header and SidecarIndex.open; tests.
    Expects: head: the head line's bytes, without the newline. path: the file, for messages.
    Returns: the SealHeader; `enc` and `ir_fp` are None when their `enc=` / `ir=` tokens are
             absent.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  EvirFormatError for a head in the retired dated format (`EVIR/<date>`, before
             2026-10-29), a head with fewer than six fields or the wrong magic, or a length that
             is not a number.
    """
    hp = head.decode("utf-8", "replace").split()
    if hp and hp[0].startswith(f"{_MAGIC}/"):
        # A head from before 2026-10-29, when the format carried a hand-kept
        # version: every such sidecar predates the schema-hash identity.
        raise EvirFormatError(
            f"{path}: written in the retired dated .evir format {hp[0].split('/', 1)[1]}; "
            f"this compiler names a format by its schema hash ({schema_hash()}) — "
            f"rebuild that module so the compiler writes it again"
        )
    if len(hp) < 6 or hp[0] != _MAGIC:
        raise EvirFormatError(f"{path}: bad head seal {hp[:1]}")
    try:
        blen = int(hp[4])
    except ValueError:
        raise EvirFormatError(f"{path}: head seal length {hp[4]!r} is not a number") from None

    def _tok(name):
        """Does:    finds the value of one optional `name=value` token after the six fixed fields.
        When:    parse_head, for `enc` and `ir`.
        Expects: name: the token name.
        Returns: the value of the first matching token; None when there is none.
        Mutates: nothing.
        Fails:   answers None when the token is absent.
        Errors:  never.
        """
        return next((o.split("=", 1)[1] for o in hp[6:] if o.startswith(f"{name}=")), None)

    return SealHeader(
        module=hp[1],
        schema_hash=hp[2],
        compiler_fp=hp[3],
        body_len=blen,
        digest=hp[5],
        enc=_tok("enc"),
        ir_fp=_tok("ir"),
    )


def read_header(path: Path) -> SealHeader:
    """Does:    reads the head seal of a sealed file, without decoding the body.
    When:    driver/build_staleness.schema_changed, comparing a staged sidecar's schema hash with
             this compiler's; tests.
    Expects: path: the `.evir` file.
    Returns: the SealHeader.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  none of its own; EvirFormatError from parse_head and an OSError opening the file
             propagate.

    A reader that only needs provenance (which compiler wrote this? which schema?)
    should not pay for a full decode, and should not open the file by hand either.
    """
    with open(path, "rb") as fh:
        head = fh.readline().rstrip(b"\n")
    return parse_head(head, path)


def split_sealed(raw: bytes, path: object = "<bytes>") -> tuple[bytes, bytes, bytes]:
    """Does:    locates the head seal, body and tail seal of a sealed `.evir`. **THE framing
             authority — every reader goes through this, tests included.**
    When:    read_evir and SidecarIndex.open; bin/run_elision_census.py; tests.
    Expects: raw: the whole file's bytes. path: the file, for messages.
    Returns: `(head, body, tail)`: the head line, exactly `body_len` body bytes, and the tail
             line.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  EvirFormatError for a file with no newline, a body encoding other than zlib or none,
             a body shorter than the seal claims or a missing tail delimiter, and any bytes after
             the tail seal (an append); and from parse_head.

    LENGTH-PREFIXED, NOT NEWLINE-SPLIT. The body is compressed, and compressed
    bytes contain 0x0A routinely — measured 1,735 of them in the kernel body,
    which made `raw.split(b"\\n")` yield 1,738 parts instead of 3 and fail as "bad
    or missing tail seal (truncated?)", blaming disk corruption for what is a
    framing mismatch.

    `body_len` is already field 5 of the head seal, so nothing new is carried:
    read the head line, then take EXACTLY that many bytes. This also reads an
    older PLAIN body unchanged (its length is equally correct), so a new reader
    is backward-compatible; an older reader meeting a compressed file fails at
    the tail seal, which the `enc=` token explains.

    WHY THIS IS A FUNCTION AND NOT FOUR LINES INSIDE `read_evir`: the tamper
    suite used to carry its OWN copy of the rule (`raw.split(b"\\n")[:3]`) and
    therefore did not notice when compression made that rule false. It kept
    passing because this module's small test fixture happened to compress to
    bytes containing no newline — until an unrelated default changed the payload
    and four seal tests went red at once. Two authorities over one question is
    the arrangement `evir/blittability.py` forbids for the same reason: the
    second one drifts silently. A test must read the artifact the way the
    compiler reads it, or it is testing a format nobody writes.
    """
    nl = raw.find(b"\n")
    if nl < 0:
        raise EvirFormatError(f"{path}: no head seal (file has no newline)")
    head = raw[:nl]

    h = parse_head(head, path)
    if h.enc not in (None, _ENC):
        raise EvirFormatError(
            f"{path}: body encoding {h.enc!r} is not supported by this compiler "
            f"(expected {_ENC!r} or an unencoded body) — rebuild the dependency"
        )
    want_len = h.body_len

    body = raw[nl + 1 : nl + 1 + want_len]
    rest = raw[nl + 1 + want_len :]
    if not rest.startswith(b"\n"):
        raise EvirFormatError(
            f"{path}: body is shorter than the seal claims ({len(body)} of {want_len} "
            f"bytes) or the tail delimiter is missing — truncated"
        )
    tail = rest[1:].split(b"\n")[0]

    # NOTHING MAY FOLLOW THE TAIL SEAL.
    #
    # The old newline-split reader caught an APPEND for free: extra content
    # changed `len(body)` and failed the length check. Length-prefixed reading
    # takes exactly `body_len` bytes and would happily ignore anything after the
    # tail — so the append attack, which §4.1 of the design explicitly claims to
    # catch, has to be re-asserted here. Caught by the tamper suite the moment the
    # framing changed, which is why that suite exists.
    trailing = rest[1 + len(tail) :]
    if trailing not in (b"", b"\n"):
        raise EvirFormatError(f"{path}: {len(trailing)} bytes follow the tail seal — appended")
    return head, body, tail


def read_evir(
    path: Path, compiler_fp: str, sch: dict | None = None
) -> "tuple[_module.IrModule, _facts.AnalysisFacts]":
    """Does:    verifies both seals, the schema and the digest, inflates the body, decodes it, and
             validates its structure.
    When:    roundtrip_check; translate/adapters/evir.decode_evir; tests. A module build opens a
             dependency through SidecarIndex.open instead.
    Expects: path: the `.evir` file. compiler_fp: accepted but unused while fingerprint
             enforcement is disabled (the DEAD-CANDIDATE 2026-09-11 block, until Phase 7). sch:
             the schema, or None to compute it.
    Returns: `(IrModule, AnalysisFacts)`.
    Mutates: nothing.
    Fails:   never quietly; every failure is FATAL.
    Errors:  EvirFormatError for a bad or missing tail seal, seals that disagree, a body length
             that differs from the seal's, a schema mismatch, a digest mismatch, a body that
             fails to decompress, a malformed body, or a failed structural validation; and from
             split_sealed / parse_head. An OSError reading the file propagates.

    A gate that cannot fully trust its input must reject it, never half-trust it —
    this file feeds the memory-safety walk, so a silently-wrong body would lower the
    floor rather than raise it.
    """
    sch = sch or schema()
    raw = Path(path).read_bytes()

    head, body, tail = split_sealed(raw, path)
    h = parse_head(head, path)
    _mod, sh, fp, dg, enc = h.module, h.schema_hash, h.compiler_fp, h.digest, h.enc
    blen = str(h.body_len)  # the tail seal compares as TEXT, byte for byte

    tp = tail.decode("utf-8", "replace").split()
    if len(tp) != 3 or tp[0] != _END:
        raise EvirFormatError(f"{path}: bad or missing tail seal (truncated?)")
    if (tp[1], tp[2]) != (blen, dg):
        raise EvirFormatError(f"{path}: head and tail seals DISAGREE — spliced file")

    if len(body) != int(blen):
        raise EvirFormatError(
            f"{path}: body is {len(body)} bytes, seal says {blen} (truncated/appended)"
        )

    want = schema_hash(sch)
    if sh != want:
        raise EvirFormatError(
            f"{path}: EvIR schema mismatch — file {sh}, this compiler {want}. "
            f"The node set changed; rebuild the dependency."
        )
    # ── PROVENANCE: `ir_fp` HARD-REJECTS; `compiler_fp` is informational ──────
    #
    # `compiler_fp` hashes the WHOLE compiler, so a reworded diagnostic rejects
    # every sidecar in existence — 1,154 invalidating commits since 2026-05-01
    # where only 227 could change what an `.evir` CONTAINS. Under a mandatory
    # load that over-rejection stops being a rebuild prompt and becomes a build
    # failure.
    #
    # `ir_fp` is the narrow replacement: the files that write a field the walk
    # TRUSTS. It is the gate because 173 of those 227 commits left `schema_hash`
    # byte-identical — a stamping rule moved and no shape hash could see it.
    #
    # FALLBACK, NOT A HOLE. An artifact written before `ir_fp` existed carries no
    # `ir=` token, and demoting `compiler_fp` unconditionally would leave exactly
    # those files with no provenance gate at all. So absence keeps the old check,
    # and the fallback retires itself as the world is rebuilt.
    # DEAD-CANDIDATE 2026-09-11 — FINGERPRINT ENFORCEMENT DISABLED UNTIL PHASE 7
    # (Brian). Not dead code: deliberately inert. The WRITER still stamps `ir_fp`
    # and `compiler_fp` on every file; nothing rejects on them.
    #
    # WHY IT IS OFF. Enforcing here was specified WRONG — as an ABSOLUTE check
    # ("does this artifact match the compiler running right now?") rather than the
    # RELATIONAL one it should be ("do the artifacts in this build agree with each
    # other?"). Under the absolute reading the running compiler is the reference
    # point, so every compiler change makes every existing artifact wrong by
    # definition. It stopped being a consistency check and became an assertion that
    # the compiler may never change — which is exactly what it did: a DEV tree could
    # not read PROD-staged artifacts, so every pre-promote gate failed and compiler
    # development was bricked.
    #
    # AND THERE IS NOTHING YET TO PROTECT. `.evir` has no consumer — the walk still
    # sees 0 dep bodies while the sidecar holds 893. Guarding an unused channel cost
    # more than the channel was worth.
    #
    # Phase 7 restores it, with the two-axis rule: SCHEMA mismatch errors only under
    # `-prod` and warns otherwise; COMPILER VERSION mismatch warns in every posture.
    # See the plan's Phase 7 section for the full specification.
    #
    # The SEAL, the DIGEST and the SCHEMA check below are UNAFFECTED and stay fatal:
    # those are integrity, not fingerprint.
    #
    # _file_ir = h.ir_fp
    # if _file_ir:
    #     _want_ir = ir_fingerprint_cached()
    #     if _file_ir != _want_ir:
    #         raise EvirFormatError(
    #             f"{path}: IR-stamping mismatch — file {_file_ir}, this compiler "
    #             f"{_want_ir}. A rule that stamps the IR changed; rebuild the "
    #             f"dependency.")
    # elif fp != compiler_fp:
    #     raise EvirFormatError(
    #         f"{path}: compiler mismatch — file {fp}, this compiler {compiler_fp}. "
    #         f"Rebuild the dependency (pre-ir_fp artifact).")
    if _digest(sh, fp, body, _mod) != dg:
        raise EvirFormatError(f"{path}: DIGEST MISMATCH — the body was modified.")

    # The seals have now verified the bytes on disk. ONLY NOW is it safe to
    # inflate — see the compress-then-seal note in seal().
    if enc == _ENC:
        try:
            body = zlib.decompress(body)
        except zlib.error as e:
            raise EvirFormatError(f"{path}: body failed to decompress ({e})") from None

    mod, fct = decode(body, sch)
    # The seals proved the BYTES are what the writer wrote. They prove nothing about
    # whether those bytes describe a sane IR — and this file feeds the memory-safety
    # walk. Validate before anyone can act on it.
    validate_structure(mod, _mod, sch, facts=fct)
    return mod, fct


# ── the round-trip self-check (V1, over REAL builds) ─────────────────────────
def first_difference(a, b, path: str = "root") -> str | None:
    """Does:    finds the FIRST structural divergence between two IR trees, as a readable path.
    When:    roundtrip_check, the engine behind the EV_EVIR_ROUNDTRIP gate; tests, including
             translate's.
    Expects: a, b: the two values. path: the location of `a` and `b`, for the message.
    Returns: a line such as `root.classes[3].name: 'A' != 'B'` for the first difference in field,
             index or key order; None when the trees are identical. Floats compare bitwise; sets
             compare as wholes; TRANSIENT dataclass fields are skipped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `a == b` on a frozen dataclass already answers the yes/no. This answers WHERE, which
    is the only form of the answer that is actionable when a 165k-node kernel tree fails
    to round-trip.

    Compares by STRUCTURE, not by `repr` — two trees can print alike and differ (a tuple
    vs a list, an int vs a bool), and those are exactly the slips a serializer makes.
    """
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            # TRANSIENT fields are not on the wire BY DESIGN — `_SCHEMA` above
            # skips them, so the reader legitimately reconstructs them as None.
            # Comparing them here asks the codec to preserve something it was
            # deliberately never given, and the answer is a guaranteed false
            # MISMATCH on every tree containing one: `ResolvedType.blit` is
            # stamped on essentially every generic type argument, so the gate
            # went red across the whole corpus and a REAL fidelity regression
            # had nowhere to show. Same predicate as the serializer, so the two
            # halves cannot drift apart again.
            if f.metadata.get("transient"):
                continue
            d = first_difference(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
            if d:
                return d
        return None
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (dict, types.MappingProxyType)):
        if set(a) != set(b):
            only = set(a) ^ set(b)
            return f"{path}: key sets differ ({len(only)} key(s), e.g. {sorted(map(str, only))[0]})"
        for k in a:
            d = first_difference(a[k], b[k], f"{path}[{k!r}]")
            if d:
                return d
        return None
    if isinstance(a, (set, frozenset)):
        return None if a == b else f"{path}: set members differ"
    if isinstance(a, float):
        # bit-exact: -0.0 != 0.0, and NaN must survive as NaN
        if struct.pack(">d", a) != struct.pack(">d", b):
            return f"{path}: float {a!r} != {b!r} (bitwise)"
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def roundtrip_check(
    root: _module.IrModule,
    path: Path,
    module_name: str,
    compiler_fp: str,
    facts: "_facts.AnalysisFacts | None" = None,
) -> str | None:
    """Does:    reads the `.evir` just WRITTEN back off disk and proves it reconstructs the exact
             tree (and facts) that produced it.
    When:    driver/sidecar_writer.write_evir_sidecar, right after the write, when
             EV_EVIR_ROUNDTRIP is on (`run_evir_roundtrip.sh`); tests.
    Expects: root: the IrModule just written. path: the file. module_name: its module (unused).
             compiler_fp: as read_evir. facts: the AnalysisFacts written, or None for an empty
             block.
    Returns: the first divergence as first_difference reports it; None when the tree and the
             facts both match.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; EvirFormatError from read_evir propagates.

    This is the fidelity property (serialize -> deserialize -> ==) checked against REAL
    IR on a REAL build, rather than against a hand-built fixture. It is the difference
    between "the codec round-trips a two-node toy" and "the codec round-trips the
    kernel", and only the second one is worth anything: the sidecar feeds the
    memory-safety walk, and a tree that comes back subtly different would not fail
    loudly — it would quietly hand that walk a lie.

    Compares against normalize_spans(root), NOT root: the writer strips machine-specific
    absolute paths on the way out, so the normalized tree — not the raw one — is what the
    file is supposed to reproduce.
    """
    got, got_facts = read_evir(path, compiler_fp)
    d = first_difference(normalize_spans(root), got, "root")
    if d:
        return d
    return first_difference(facts or _facts.AnalysisFacts(), got_facts, "facts")
