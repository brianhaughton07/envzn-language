# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/sidecar_index.py — the LAZY sidecar reader (design §3.1).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.sidecar_index
#
# WHY LAZY IS MANDATORY, NOT AN OPTIMIZATION. Every module is a SEPARATE `evc`
# process — `epm/src/Builder.ev:128` shells out per module — so "opens once per
# session" means once per MODULE. An eager mandatory load adds +126 s to
# `run_fallback_census.sh`, an ENFORCED PROMOTE GATE: 45 s -> 171 s, 3.8x. With
# this index it is +8 s. §3.1 therefore GATES §5.2 — the mandatory load cannot
# ship before the lazy reader, which is the order Phase 3 follows.
#
# HOW IT CAN BE LAZY AT ALL. A node encodes as a self-identifying positional
# array `[kind_id, f0, f1, …]` with strings interned into an atom table, so the
# raw JSON tree is NAVIGABLE without constructing a single `Ir*`. Object
# construction plus validation is ~95% of the eager cost, and this pays neither
# until a body is actually asked for.
#
# WHAT LAZINESS DOES NOT BUY, stated so nobody re-derives it hopefully: it is a
# TIME win, not a memory win. The raw tree retains 38.1 MB against the decoded
# graph's 37.7 MB, so an index holding the tree PLUS memoized bodies retains MORE
# than an eager decode. It wins because the walk enters tens of methods, not
# because the tree is cheap to hold.
#
# NAVIGATION REQUIRES `schema()`. The encoding is ambiguous — a node and a
# `list[int]` field are both JSON int-lists — which is why `_Codec.dec` is
# type-directed and why the kind table is not optional. `schema()` is 6.8 ms and
# was not cached anywhere; it is process-cached here.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import json
import zlib
from pathlib import Path

from . import facts as _facts
from . import module as _module
from . import serialize as S

_SCHEMA_CACHE: dict | None = None

# ── COST COUNTERS — the deterministic half of Phase 3's build-time ceiling ────
#
# Wall-clock cannot be ratcheted without flaking, but the thing worth guarding is
# not "how many milliseconds" — it is WHETHER THE LOAD IS STILL LAZY. If someone
# reverts to an eager decode, the seconds move on a loaded machine and stay put on
# an idle one, while these counters move every time and by the same amount.
#
# `opens` also catches the other regression this design fears: a reader that
# re-opens a dependency per query instead of memoizing per MODULE, which P0.1
# measured as 7 reach attempts collapsing to 4 opens.
COUNTERS = {"opens": 0, "bodies": 0, "indexes": 0, "validations": 0}


def reset_counters() -> None:
    """Does:    sets every cost counter in COUNTERS back to zero.
    When:    tests, before they count what one open does (test_sidecar_lazy_validation); no
             caller in the compiler.
    Expects: nothing.
    Returns: nothing.
    Mutates: COUNTERS: every entry set to 0.
    Fails:   never.
    Errors:  never.
    """
    for k in COUNTERS:
        COUNTERS[k] = 0


def cached_schema() -> dict:
    """Does:    returns `schema()`, computed once per process and reused.
    When:    SidecarIndex.open when its caller passes no schema, and
             driver/sidecars._load_dep_sidecar before it opens a dependency's sidecar; tests.
    Expects: nothing.
    Returns: the schema dict, the same object on every call.
    Mutates: _SCHEMA_CACHE, set on the first call.
    Fails:   never.
    Errors:  none of its own; EvirFormatError from `serialize.schema` propagates when a node's
             type hints cannot be resolved.

    Measured at 6.8 ms and recomputed on every call. That is noise in a single
    eager decode and is not noise when a reader opens once per module across a
    372-target fan-out.
    """
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        _SCHEMA_CACHE = S.schema()
    return _SCHEMA_CACHE


def _validation_cache_dir() -> Path:
    """Does:    names the directory where structural-validation verdicts live.
    When:    _key_file, for every lookup and every write of a cached PASS.
    Expects: nothing; reads EV_EVIR_VALIDATION_CACHE and XDG_CACHE_HOME from the environment.
    Returns: EV_EVIR_VALIDATION_CACHE as a Path when it is set (the override for tests and CI);
             otherwise `<XDG_CACHE_HOME or ~/.cache>/envzn/evir-validated`. Outside the tree by
             default, because the staged `lib/` is committed.
    Mutates: nothing; the directory is not created here.
    Fails:   never.
    Errors:  none of its own; RuntimeError from Path.home() propagates when no home directory can
             be found.
    """
    import os

    env = os.environ.get("EV_EVIR_VALIDATION_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "envzn" / "evir-validated"


def _key_file(key: tuple) -> Path:
    """Does:    names the cache file that records a PASS for one validation key.
    When:    _validated and _remember_validated.
    Expects: key: a tuple of strings, `(schema hash, digest, module name)` as SidecarIndex.open
             builds it.
    Returns: a Path inside the validation cache directory, named by the SHA-256 of the key's
             fields joined by NUL.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; as _validation_cache_dir.
    """
    import hashlib

    return _validation_cache_dir() / hashlib.sha256("\0".join(key).encode()).hexdigest()


def _validated(key: tuple) -> bool:
    """Does:    tests whether a PASS is cached for this validation key.
    When:    SidecarIndex.open, before it pays for a structural validation.
    Expects: key: as _key_file.
    Returns: True when the cache file exists; False when it does not.
    Mutates: nothing.
    Fails:   answers False when the cache cannot be read (an OSError), so the artifact is
             validated again rather than trusted.
    Errors:  none of its own; as _validation_cache_dir.
    """
    try:
        return _key_file(key).is_file()
    except OSError:
        return False


def _remember_validated(key: tuple) -> None:
    """Does:    records a PASS for this validation key in the on-disk cache.
    When:    SidecarIndex.open, after validate_structure accepts the artifact. A refusal is never
             recorded.
    Expects: key: as _key_file.
    Returns: nothing.
    Mutates: the file system: creates the cache directory when needed and writes one file holding
             the key's fields, tab-separated.
    Fails:   does nothing when the cache is unwritable (an OSError). Best effort: an unwritable
             cache only costs the next open a re-validation, never a wrong answer.
    Errors:  none of its own; as _validation_cache_dir.
    """
    try:
        f = _key_file(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("\t".join(key) + "\n")
    except OSError:
        pass


class SidecarIndex:
    """A `.evir` opened for QUERY rather than for decode.

    Surface is §3.1's, verbatim:

        open(path, schema_hash)
        contract(mid) -> MethodContract | None    # tier 1: O(1), no body decode
        body(mid)     -> IrMethod | None          # tier 2: on demand, memoized
        implementers(iface_instantiation) -> tuple[Descriptor, ...]
        dense_id(descriptor) -> int

    THREE COST TIERS, tried in order (§3.1): ① the contract cache — O(1), no body
    decode; ② the lazy indexed body — paid per method actually walked, memoized;
    ③ unavailable (FOREIGN/UNSAFE, or a genuinely missing sidecar, §5.2).
    """

    __slots__ = (
        "path",
        "module_name",
        "_atoms",
        "_tree",
        "_facts_tree",
        "_codec",
        "_kinds",
        "_by_method",
        "_bodies",
        "_facts",
        "_sch",
        "_contracts",
    )

    # Declared for the type checker: `open` builds the instance through
    # `__new__`, so mypy cannot infer these from an `__init__` that does not exist.
    path: Path
    module_name: str
    _atoms: list
    _tree: list
    _facts_tree: "list | None"
    _codec: "S._Codec"
    _kinds: list
    _by_method: "dict | None"
    _bodies: dict
    _facts: "_facts.AnalysisFacts | None"
    _sch: dict
    _contracts: "dict | None"

    # ── open ────────────────────────────────────────────────────────────────
    @classmethod
    def open(
        cls, path, schema_hash: str, sch: dict | None = None, compiler_fp: str | None = None
    ) -> "SidecarIndex":
        """Does:    opens a `.evir` for QUERY: checks the seals, the schema and (once per artifact)
                 the structure, then keeps the raw JSON tree. NO `Ir*` is built.
        When:    driver/sidecars._load_dep_sidecar, once per dependency in a module build; tests.
        Expects: path: the `.evir` file. schema_hash: the schema hash the caller expects, or ""
                 to skip that comparison. sch: the schema, or None for cached_schema().
                 compiler_fp: accepted but unused while fingerprint enforcement is disabled (the
                 DEAD-CANDIDATE 2026-09-11 block below, until Phase 7).
        Returns: a new SidecarIndex with no method index built and no body decoded.
        Mutates: COUNTERS["opens"] on every open, COUNTERS["validations"] when the artifact had
                 no cached PASS; the on-disk validation cache, on a PASS.
        Fails:   never quietly; every defect below raises.
        Errors:  EvirFormatError for a schema mismatch (the file against this compiler, or
                 against `schema_hash`), a bad or missing tail seal, head and tail seals that
                 disagree, a digest mismatch, a malformed body, or a failed structural
                 validation; and from split_sealed / parse_head for a bad head seal or framing.
                 An OSError reading the file and a zlib.error from a body that will not inflate
                 propagate unwrapped.

        The seals are still verified in full. Laziness is about what is
        CONSTRUCTED, never about what is TRUSTED — this file feeds the
        memory-safety walk, and a reader that skipped the digest to save
        milliseconds would be trading the floor for a speed-up.
        """
        self = cls.__new__(cls)
        self._sch = sch or cached_schema()
        p = Path(path)
        raw = p.read_bytes()

        # Framing and header come from `serialize` — the ONE authority on the
        # layout. A second copy here is the drift this file cannot afford.
        head, body, tail = S.split_sealed(raw, p)
        hdr = S.parse_head(head, p)

        want = S.schema_hash(self._sch)
        if hdr.schema_hash != want:
            raise S.EvirFormatError(
                f"{p}: EvIR schema mismatch — file {hdr.schema_hash}, this "
                f"compiler {want}. The node set changed; rebuild the dependency."
            )
        # PROVENANCE: `ir_fp` hard-rejects; `compiler_fp` falls back.
        #
        # This was an INTERIM `compiler_fp` check, taken because dropping it
        # before `ir_fp` existed would have left the reader with no provenance
        # gate at all — a silent weakening found the hard way, when this index
        # accepted a sidecar `read_evir` correctly refused. `ir_fp` now exists, so
        # the interim check becomes the FALLBACK for artifacts written before it.
        # DEAD-CANDIDATE 2026-09-11 — FINGERPRINT ENFORCEMENT DISABLED UNTIL PHASE 7
        # (Brian). Mirrors the identical block in `serialize.read_evir`; read the
        # full rationale there. This reader duplicates the CHECK by design (§3.1 is
        # the lazy path), so it must duplicate the DISABLING too — leaving one of
        # the two live would block exactly the path `_load_dep_sidecar` takes, which
        # is the one that matters.
        #
        # The schema check and the seal/digest verification below are UNAFFECTED.
        #
        # if hdr.ir_fp:
        #     want_ir = S.ir_fingerprint_cached()
        #     if hdr.ir_fp != want_ir:
        #         raise S.EvirFormatError(
        #             f"{p}: IR-stamping mismatch — file {hdr.ir_fp}, this compiler "
        #             f"{want_ir}. A rule that stamps the IR changed; rebuild the "
        #             f"dependency.")
        # elif compiler_fp and hdr.compiler_fp != compiler_fp:
        #     raise S.EvirFormatError(
        #         f"{p}: compiler mismatch — file {hdr.compiler_fp}, this compiler "
        #         f"{compiler_fp}. Rebuild the dependency (pre-ir_fp artifact).")
        if schema_hash and hdr.schema_hash != schema_hash:
            raise S.EvirFormatError(
                f"{p}: caller expected schema {schema_hash}, file carries {hdr.schema_hash}"
            )

        # The tail seal must agree with the head, and the body must digest to
        # what both claim. `read_evir` does this and then decodes; here it is the
        # same check without the decode.
        tp = tail.decode("utf-8", "replace").split()
        if len(tp) != 3 or tp[0] != S._END:
            raise S.EvirFormatError(f"{p}: bad or missing tail seal (truncated?)")
        if (tp[1], tp[2]) != (str(hdr.body_len), hdr.digest):
            raise S.EvirFormatError(f"{p}: head and tail seals DISAGREE — spliced file")
        # The digest binds (schema_hash, compiler_fp, module name, body): a file
        # copied under another module's name fails here (#76 Phase 4).
        if S._digest(hdr.schema_hash, hdr.compiler_fp, body, hdr.module) != hdr.digest:
            raise S.EvirFormatError(f"{p}: DIGEST MISMATCH — the body was modified.")

        plain = zlib.decompress(body) if hdr.enc == "zlib" else body
        try:
            blob = json.loads(plain.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise S.EvirFormatError(f"{p}: malformed .evir body: {exc}") from exc

        # STRUCTURE, once per artifact (#76 Phase 4). The seals prove the bytes are
        # what a writer wrote, not that they describe a sane IR — and a forger holds
        # the same compiler. `read_evir` validates; this path did not. The verdict
        # costs a full decode, so a PASS is cached on disk under the key that names
        # these exact bytes; a refusal is never cached.
        key = (hdr.schema_hash, hdr.digest, hdr.module)
        if not _validated(key):
            COUNTERS["validations"] += 1
            mod, fct = S.decode(plain, self._sch)
            S.validate_structure(mod, hdr.module, self._sch, facts=fct)
            _remember_validated(key)

        self.path = p
        self.module_name = hdr.module
        self._atoms = list(blob["atoms"])
        self._tree = blob["tree"]
        self._facts_tree = blob.get("facts")
        self._codec = S._Codec(self._sch)
        self._codec.atoms = self._atoms
        self._kinds = self._codec.kinds
        self._bodies = {}
        self._facts = None
        # THE METHOD INDEX IS LAZY TOO. §3.1 prices `open` at 145 ms and the full
        # MethodId index as "a FURTHER 25 ms over 895 methods" — a separate cost,
        # because a full MethodId carries the signature and building one decodes
        # `params` and `returns`. A consumer that opens a dependency and never
        # asks it anything should pay neither.
        self._by_method = None
        self._contracts = None
        COUNTERS["opens"] += 1
        return self

    # ── indexing, without constructing anything ─────────────────────────────
    def _kind_of(self, node) -> str | None:
        """Does:    names the node kind of a raw positional node.
        When:    every navigation step of the index: _build_raw_method_map,
                 _index_constructors_and_cleanup, _sig_types, _owner_tid, class_ids,
                 foreign_bind, declared_class and _without_bodies.
        Expects: node: a raw JSON value the caller knows from CONTEXT sits in a node slot.
        Returns: the kind name; None when `node` is not a non-empty list headed by an int, or its
                 kind id is out of range.
        Mutates: nothing.
        Fails:   answers None, never raises, for a value that is not a node.
        Errors:  never.

        A node is `[kind_id, …]`; a `list[int]` field is also a list of ints.
        The caller must therefore know from CONTEXT that a slot holds a node —
        which is exactly why navigation needs the schema and why this is never
        used to guess.
        """
        if not (isinstance(node, list) and node and isinstance(node[0], int)):
            return None
        i = node[0]
        return self._kinds[i] if 0 <= i < len(self._kinds) else None

    def _field(self, node, kind: str, name: str):
        """Does:    reads one named field of a raw positional node, through the schema's field
                 order.
        When:    every navigation step of the index that reads a field.
        Expects: node: a raw node. kind: its kind name, a key of the schema. name: the field to
                 read.
        Returns: the raw field value; None when the kind has no such field or the node is too
                 short to hold it.
        Mutates: nothing.
        Fails:   answers None for a missing field or a short node.
        Errors:  none of its own; KeyError when `kind` is not in the schema.
        """
        _cls, fields, _hints = self._sch[kind]
        try:
            return node[1 + fields.index(name)]
        except (ValueError, IndexError):
            return None

    def _atom(self, v) -> str | None:
        """Does:    looks up an interned string in the atom table.
        When:    _build_raw_method_map (member names), _owner_tid (host names) and foreign_bind
                 (bind names).
        Expects: v: a raw value; an atom index when the slot holds a string.
        Returns: the string; None when `v` is not an int or is out of range.
        Mutates: nothing.
        Fails:   answers None for anything that is not a valid atom index.
        Errors:  never.
        """
        return self._atoms[v] if isinstance(v, int) and 0 <= v < len(self._atoms) else None

    def _index(self) -> dict:
        """Does:    returns the method index, building it on the first call.
        When:    method_ids and body.
        Expects: nothing.
        Returns: the dict _build_raw_method_map builds: `seam_key(MethodId)` -> raw subtree.
        Mutates: self._by_method and COUNTERS["indexes"], on the first call only.
        Fails:   never.
        Errors:  none of its own; a decode error from _build_raw_method_map propagates.
        """
        if self._by_method is None:
            self._by_method = self._build_raw_method_map()
            COUNTERS["indexes"] += 1
        return self._by_method

    def _build_raw_method_map(self) -> dict:
        """Does:    maps every body this module holds, keyed by `seam_key(MethodId)`, to the RAW
                 subtree of its node. No `Ir*` built.
        When:    _index, the first time the index is asked for a method.
        Expects: nothing.
        Returns: the dict: the methods, operators and helpers of every class, namespace,
                 interface, struct and CONVERSIONS host, plus each host's INITs and CLEANUP
                 (_index_constructors_and_cleanup). On a key collision the first entry is kept.
                 Empty when the tree's root is not an IrModule.
        Mutates: nothing; only the signature types are decoded, to build the keys.
        Fails:   skips a host or member whose kind cannot be read and a member whose name is not
                 an atom; answers {} for a root that is not an IrModule.
        Errors:  none of its own; a decode error from _sig_types or _owner_tid propagates.

        DELIBERATELY NOT NAMED `index_methods`, and not a call to
        `shape_queries.index_methods`. That query indexes DECODED `IrModule`s by
        `(owner_name, method_name)`; this walks an UNDECODED JSON tree and keys on
        the full `MethodId`. Different input, different key, different cost.

        `test_shape_queries.py` guards the name because `index_methods` once had
        five copies and two had DRIFTED — build_ir indexed interfaces and dep
        modules, verify did not, so the same call resolved to params in one phase
        and to None in the other. A second definition wearing that name is how
        that happened; this one says what it actually is.

        A full MethodId index costs ~25 ms over 895 methods and showed ZERO key
        collisions, so §4.3's full-signature key does hold in practice.
        """
        out: dict = {}
        root_kind = self._kind_of(self._tree)
        if root_kind != "IrModule":
            return out

        for host_field in ("classes", "namespaces", "interfaces", "structs", "conversions"):
            hosts = self._field(self._tree, "IrModule", host_field) or []
            if not isinstance(hosts, list):
                continue
            for host in hosts:
                hk = self._kind_of(host)
                if hk is None:
                    continue
                owner_tid = self._owner_tid(host, hk)
                # EVERY body, keyed as `verify.ir_cfg.member_keys` keys it — the one
                # enumeration the CFG cache and the walk share (#76 Phase 4). The
                # index used to read `methods` alone, so a dependency's INIT, extra
                # INIT, CLEANUP and CONVERSIONS operators were never reachable.
                self._index_constructors_and_cleanup(host, hk, owner_tid, out)
                members = [
                    m
                    for f in ("methods", "operators", "helpers")
                    for m in (self._field(host, hk, f) or [])
                ]
                for m in members:
                    mk = self._kind_of(m)
                    if mk is None:
                        continue
                    # An operator has no name: `method_id_of` reads it as "".
                    nm = self._atom(self._field(m, mk, "name")) if mk != "IrConversionOp" else ""
                    if nm is None:
                        continue
                    # FULL SIGNATURE, not (owner, name). An arity or name-only key
                    # is NOT unique — Envzn overloads by argument TYPE, and the
                    # measured collisions are real: 12 METHOD and 8 INIT, with
                    # `DataValue.INIT/1` alone carrying four overloads. A map keyed
                    # that way binds one method's facts to another's, and an
                    # overlay keyed that way splices the wrong body into the wrong
                    # constructor. Both are silent miscompiles.
                    # `params_declared=True`: these params ARE a declaration's,
                    # and `facts.method_id_of` — how every reader names a body it
                    # wants — sets the same. Left False, the flag alone made every
                    # such lookup miss (2026-09-29).
                    mid = _facts.MethodId(
                        owner=owner_tid,
                        name=nm,
                        params=self._sig_types(m, mk, "params"),
                        # `method_id_of` keys the extra return slots too; without
                        # them a multi-return method's lookup missed.
                        returns=(
                            self._sig_types(m, mk, "return_type")
                            + self._sig_types(m, mk, "extra_returns")
                        ),
                        params_declared=True,
                    )
                    out.setdefault(_facts.seam_key(mid), m)
        return out

    def _index_constructors_and_cleanup(self, host, kind: str, owner_tid, out: dict) -> None:
        """Does:    adds one host's INIT, extra INITs and CLEANUP to the method index.
        When:    _build_raw_method_map, for each host, before its methods.
        Expects: host: a raw host node. kind: its kind name. owner_tid: its TypeId, or None. out:
                 the index being built.
        Returns: nothing.
        Mutates: out: the INIT under `INIT` + its params; each extra INIT under `INIT#n` (the CFG
                 key, n from 1) and under `INIT` + its params (how `ref_lifecycle` asks —
                 overloads differ by parameter type, so that key is unique); a non-empty CLEANUP
                 under `~CLEANUP` as a `("~CLEANUP", statements)` tuple, because its body is a
                 statement tuple rather than a node. An existing key is never overwritten.
        Fails:   skips a slot that is not an IrInit, and a missing or empty CLEANUP.
        Errors:  none of its own; a decode error from _sig_types propagates.
        """

        def ctor_key(raw, name):
            """Does:    builds the index key for one constructor under a given name.
            When:    _index_constructors_and_cleanup, for the INIT and for each extra INIT.
            Expects: raw: a raw IrInit node. name: `INIT` or `INIT#n`.
            Returns: the `seam_key` of a MethodId with the host as owner, that name, the INIT's
                     parameter types, no returns, and params_declared=True.
            Mutates: nothing.
            Fails:   never.
            Errors:  none of its own; a decode error from _sig_types propagates.
            """
            return _facts.seam_key(
                _facts.MethodId(
                    owner=owner_tid,
                    name=name,
                    params_declared=True,
                    params=self._sig_types(raw, "IrInit", "params"),
                    returns=(),
                )
            )

        init = self._field(host, kind, "init")
        if self._kind_of(init) == "IrInit":
            out.setdefault(ctor_key(init, "INIT"), init)
        for i, extra in enumerate(self._field(host, kind, "extra_inits") or []):
            if self._kind_of(extra) != "IrInit":
                continue
            out.setdefault(ctor_key(extra, f"INIT#{i + 1}"), extra)
            out.setdefault(ctor_key(extra, "INIT"), extra)
        cleanup = self._field(host, kind, "cleanup")
        if isinstance(cleanup, list) and cleanup:
            out.setdefault(
                _facts.seam_key(
                    _facts.MethodId(
                        owner=owner_tid,
                        name="~CLEANUP",
                        params=(),
                        returns=(),
                        params_declared=True,
                    )
                ),
                ("~CLEANUP", cleanup),
            )

    def _sig_types(self, m, kind: str, field: str) -> tuple:
        """Does:    decodes one signature slot of a raw member node to ResolvedTypes — the only
                 decode the index itself does.
        When:    _build_raw_method_map (`params`, `return_type`, `extra_returns`) and ctor_key
                 (`params`).
        Expects: m: a raw member node. kind: its kind name. field: `return_type`, or a field
                 holding a list of IrParams (`params`, `extra_returns`).
        Returns: a tuple of ResolvedType: one for a present `return_type`, or one per parameter
                 that has a type; () when the slot is absent.
        Mutates: nothing.
        Fails:   skips a parameter whose kind cannot be read or that has no type; answers () for
                 a missing slot or a return type that decodes to None.
        Errors:  none of its own; EvirFormatError from _Codec.dec propagates.
        """
        raw = self._field(m, kind, field)
        if raw is None:
            return ()
        from compiler.common.resolved_type import ResolvedType

        if field == "return_type":
            got = self._codec.dec(raw, ResolvedType)
            return (got,) if got is not None else ()
        out = []
        for p in raw if isinstance(raw, list) else []:
            pk = self._kind_of(p)
            if pk is None:
                continue
            ty = self._field(p, pk, "type")
            if ty is not None:
                out.append(self._codec.dec(ty, ResolvedType))
        return tuple(out)

    def _owner_tid(self, host, kind: str):
        """Does:    decodes a host's TypeId. It carries the MODULE, which is what keeps two
                 same-named classes from different modules apart.
        When:    _build_raw_method_map, class_ids and declared_class.
        Expects: host: a raw host node. kind: its kind name.
        Returns: the decoded `id` when it is a TypeId node; otherwise `TypeId(name, None, this
                 module)` built from the host's name; None when the host has neither.
        Mutates: nothing.
        Fails:   answers None for a host with neither an id nor a name.
        Errors:  none of its own; EvirFormatError from _Codec.dec propagates.
        """
        from compiler.common.resolved_type import TypeId

        tid = self._field(host, kind, "id")
        if self._kind_of(tid) == "TypeId":
            return self._codec.dec(tid, TypeId)
        nm = self._atom(self._field(host, kind, "name"))
        return TypeId(nm, None, self.module_name) if nm else None

    # ── the query surface ───────────────────────────────────────────────────
    def class_ids(self) -> tuple:
        """Does:    lists every CLASS this module declares, as `TypeId`s. No body decoded.
        When:    common/type_resolution.sidecar_class_infos, registering a dependency's classes
                 in the type universe.
        Expects: nothing.
        Returns: a tuple of TypeId, in declaration order; () when the root is not an IrModule or
                 its `classes` slot is not a list.
        Mutates: nothing.
        Fails:   skips an entry that is not an IrClass or yields no TypeId; answers () for a
                 malformed root.
        Errors:  none of its own; EvirFormatError from decoding a TypeId propagates.

        DECLARATIONS ONLY, and the distinction is the whole point: this runs for
        every build that has a dep sidecar, so materializing bodies to learn a
        class's name would undo 3B on the hottest path there is. It reads the raw
        positional tree with the same navigation `_build_raw_method_map` uses.

        Its consumer is the type-universe registration: `.headers` publishes a
        module's PUBLIC surface, so a kernel-internal class is absent from it — ten
        of them, referenced 1,789 times inside kernel bodies the walk now reads.
        """
        out: list = []
        if self._kind_of(self._tree) != "IrModule":
            return ()
        hosts = self._field(self._tree, "IrModule", "classes") or []
        if not isinstance(hosts, list):
            return ()
        for h in hosts:
            if self._kind_of(h) != "IrClass":
                continue
            tid = self._owner_tid(h, "IrClass")
            if tid is not None:
                out.append(tid)
        return tuple(out)

    def foreign_bind(self, name: str):
        """Does:    decodes the one `FOREIGN BIND` this module declares under `name` (plan Phase 5).
        When:    driver/foreign_resolution.resolve_foreign, once `.headers` has no answer for a
                 bind a dependency's template body calls.
        Expects: name: the bind's name.
        Returns: the IrForeignBind; None when the module declares no bind of that name or the
                 root is not an IrModule.
        Mutates: nothing; nothing is cached, because a consumer asks for a handful at most.
        Fails:   answers None for a miss.
        Errors:  none of its own; EvirFormatError from the decode propagates.

        `.headers` never publishes a substrate bind ("relocate the cost inward"),
        but a dependency's template body calls them, so a consumer that instantiates
        it looks here once `.headers` has no answer. Only the matching node is
        decoded.
        """
        from compiler.evir.nodes import IrForeignBind

        if self._kind_of(self._tree) != "IrModule":
            return None
        for raw in self._field(self._tree, "IrModule", "foreign_binds") or []:
            if (
                self._kind_of(raw) == "IrForeignBind"
                and self._atom(self._field(raw, "IrForeignBind", "name")) == name
            ):
                return self._codec.dec(raw, IrForeignBind)
        return None

    def declared_class(self, name: str):
        """Does:    decodes one CLASS this module declares, WITHOUT its method and INIT bodies.
        When:    common/identity_facts._own_members, listing a dependency type's members for
                 `IDENTITY(dep::T)`.
        Expects: name: the class's bare name.
        Returns: the IrClass with every method and INIT body empty; None when the module declares
                 no class of that name or the root is not an IrModule.
        Mutates: nothing; the bodies are blanked in a COPY of the raw node, so
                 `materialized_count` does not move.
        Fails:   answers None for a miss.
        Errors:  none of its own; EvirFormatError from the decode propagates.

        What `IDENTITY(dep::T)` asks: a dependency type's members. `.headers` is not
        enough — it publishes neither a PRIVATE method nor a CLEANUP, and IDENTITY
        lists members of every access level — so the member list comes from here.
        Asking costs the signatures. The CLEANUP body is decoded as it is: whether
        it is empty is the only record that the class declares one.
        """
        from compiler.evir.nodes import IrClass

        if self._kind_of(self._tree) != "IrModule":
            return None
        for raw in self._field(self._tree, "IrModule", "classes") or []:
            if self._kind_of(raw) != "IrClass":
                continue
            tid = self._owner_tid(raw, "IrClass")
            if tid is None or tid.name != name:
                continue
            return self._codec.dec(self._without_bodies(raw), IrClass)
        return None

    def _without_bodies(self, raw):
        """Does:    copies a raw `IrClass` node with its method and INIT bodies (and their pad
                 tables, and the class's own `cleanup_pads`) emptied. The CLEANUP body is kept
                 (see `declared_class`).
        When:    declared_class, before it decodes the class.
        Expects: raw: a raw IrClass node that matches the schema.
        Returns: the copy; each member it blanked is a copy too.
        Mutates: nothing; `raw` and its members are unchanged.
        Fails:   never.
        Errors:  none of its own; IndexError for a raw node shorter than the schema's IrClass.
        """
        _cls, cfields, _h = self._sch["IrClass"]
        out = list(raw)

        def blank(node, kind):
            """Does:    copies one raw member node with its `body` and `cleanup_pads` slots emptied.
            When:    _without_bodies, for each method, each extra INIT and the INIT.
            Expects: node: a raw node. kind: the kind it must be, `IrMethod` or `IrInit`.
            Returns: the blanked copy; `node` itself, unchanged, when it is not of that kind.
            Mutates: nothing.
            Fails:   returns the node as it is when its kind does not match; leaves a slot alone
                     when the kind lacks it or the node is too short to hold it.
            Errors:  never.
            """
            if self._kind_of(node) != kind:
                return node
            _c, fields, _hh = self._sch[kind]
            copy = list(node)
            for slot in ("body", "cleanup_pads"):
                if slot in fields and 1 + fields.index(slot) < len(copy):
                    copy[1 + fields.index(slot)] = []
            return copy

        def at(name):
            """Does:    gives the position of an IrClass field in a raw IrClass node.
            When:    _without_bodies.
            Expects: name: an IrClass field name.
            Returns: 1 + the field's index in the schema's field order (slot 0 holds the kind
                     id).
            Mutates: nothing.
            Fails:   never.
            Errors:  ValueError when IrClass has no such field.
            """
            return 1 + cfields.index(name)

        out[at("methods")] = [blank(m, "IrMethod") for m in (raw[at("methods")] or [])]
        out[at("extra_inits")] = [blank(i, "IrInit") for i in (raw[at("extra_inits")] or [])]
        if raw[at("init")] is not None:
            out[at("init")] = blank(raw[at("init")], "IrInit")
        out[at("cleanup_pads")] = []
        return out

    def method_ids(self) -> tuple:
        """Does:    lists every key in the method index.
        When:    evir/build_ir/driver, for the EV_OVERLAY_DEBUG census; tests.
        Expects: nothing.
        Returns: a tuple of the seam-keyed MethodIds (and `INIT#n` / `~CLEANUP` keys) this module
                 holds.
        Mutates: as _index: builds the index on the first call.
        Fails:   never.
        Errors:  none of its own; as _index.
        """
        return tuple(self._index())

    def body(self, mid) -> "object | None":
        """Does:    materializes one body by its MethodId, memoized (tier 2).
        When:    evir/module.EvIR.dep_body, when the verify walk or the emitter asks for a
                 dependency's body; tests.
        Expects: mid: a MethodId; it is looked up under its `seam_key`.
        Returns: the decoded node (an IrMethod, an IrInit, or a conversion operator), a tuple of
                 statements for a `~CLEANUP`, or None when this module holds no such body.
        Mutates: self._bodies and COUNTERS["bodies"] on a first decode; the method index on the
                 first call (as _index).
        Fails:   answers None for a miss.
        Errors:  none of its own; EvirFormatError from the decode propagates.

        A MISS RETURNS None, it does not raise. An ordinary absence ("not in this
        module") and a corrupt artifact are different answers to the walk: one is
        a lookup that moves on, the other is a refusal. Collapsing them would
        make every miss look like a reason to stop.
        """
        # BOTH SIDES OF THE SEAM READ ONE KEY (gh #486): the index is built under
        # `seam_key`, so the question is asked under it too. A consumer's signature
        # names its OWN instances; this sidecar's names this module's.
        mid = _facts.seam_key(mid)
        hit = self._bodies.get(mid)
        if hit is not None:
            return hit
        raw = self._index().get(mid)
        if raw is None:
            return None
        if isinstance(raw, tuple):  # ("~CLEANUP", [stmt, …])
            node = tuple(self._codec.dec(s, None) for s in raw[1])
        else:
            node = self._codec.dec(raw, None)
        self._bodies[mid] = node
        COUNTERS["bodies"] += 1
        return node

    def facts(self):
        """Does:    decodes the `AnalysisFacts` block, once. Small next to the tree.
        When:    contract; verify/refwalk_shadow._cross_module_retention.
        Expects: nothing.
        Returns: the AnalysisFacts; an empty AnalysisFacts when the file carries none.
        Mutates: self._facts, on the first call.
        Fails:   never.
        Errors:  none of its own; EvirFormatError from the decode propagates.
        """
        if self._facts is None:
            self._facts = (
                self._codec.dec(self._facts_tree, _facts.AnalysisFacts) or _facts.AnalysisFacts()
            )
        return self._facts

    def contract(self, mid):
        """Does:    looks up a method's contract in the facts' contract cache (tier 1 — O(1), no
                 body decode).
        When:    verify/escape_flow.make_returns_ref, asking whether a dependency method returns
                 a reference.
        Expects: mid: a MethodId; both sides are compared under `seam_key` (gh #486).
        Returns: the contract; None when the cache is empty or has no entry for `mid`.
        Mutates: self._contracts, the re-keyed table, on the first lookup against a non-empty
                 cache; self._facts as facts().
        Fails:   answers None for a miss.
        Errors:  none of its own; as facts().
        """
        table = getattr(self.facts(), "contracts", None)
        if not table:
            return None
        # The contracts were keyed by this module's own build, so they name its
        # instances by THIS module; `seam_key` both sides (gh #486).
        if self._contracts is None:
            self._contracts = {_facts.seam_key(k): v for k, v in table.items()}
        return self._contracts.get(_facts.seam_key(mid))

    def materialized_count(self) -> int:
        """Does:    counts the BODIES built so far — the laziness assertion.
        When:    evir/build_ir/driver, for the EV_OVERLAY_DEBUG census; tests that prove a query
                 stayed lazy.
        Expects: nothing.
        Returns: the number of bodies memoized by `body`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Bodies only, deliberately. The method index decodes signatures to build
        its keys (§3.1 prices that at 25 ms), so counting every constructed
        object would conflate "indexed the file" with "decoded its contents",
        and the second is the cost this class exists to defer.
        """
        return len(self._bodies)

    def root(self) -> "_module.IrModule":
        """Does:    decodes the whole module. The ESCAPE HATCH, not the normal path — calling this
                 pays the eager price the index exists to avoid.
        When:    driver/pipeline, building the dispatch plan of an executable over its
                 dependencies' sidecars; tests.
        Expects: nothing.
        Returns: the IrModule.
        Mutates: nothing; the result is not cached, so each call decodes again.
        Fails:   never.
        Errors:  none of its own; EvirFormatError from the decode propagates.
        """
        return self._codec.dec(self._tree, _module.IrModule)
