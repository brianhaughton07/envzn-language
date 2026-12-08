# compiler/driver/build_plan.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Writing `module_plan.json` — the build plan epm reads to compile and link what the compiler
emitted."""

from __future__ import annotations

import sys

from compiler.common import ces
from compiler.driver.build_flags import _shared_lib_name
from compiler.driver.dependencies import _dep_artifact_dir


def _include_dirs_of(includes: list) -> list:
    """Does:    strips the `-I` flags back to bare DIRECTORIES, de-duplicated, first
             occurrence kept, order preserved.
    When:    driver/module_build.compile_module, filling `includeDirs` for
             _write_module_plan.
    Expects: includes: the compile flags; entries that are not `-I` strings are skipped.
    Returns: the directories as a new list; empty when there is no `-I` flag.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The plan publishes PATHS, never flag syntax: whoever compiles turns a path
    into `-I`. That keeps the compiler out of the business of spelling flags,
    which is `epm/build-config.json`'s job, while still publishing the one thing
    only the compiler knows — WHERE it put what it emitted, and which dependency
    `native/` dirs a consumer needs (the rule a hand-rolled clang step
    provably cannot reproduce: driver/module_build.compile_module).

    DE-DUPLICATED, first occurrence kept. The same directory legitimately arrives
    more than once because it is added for more than one REASON — the kernel's
    own `native/` is both "this module's native dir" and "the kernel's", and a
    module whose dependency resolves from `lib/` gets `lib/` once per dependency
    that lives there. A repeated `-I` costs clang nothing, which is why this went
    unnoticed on the compiler's own path; but the plan is a published FACT that
    two build systems read and a human diffs, and a list that says the same
    directory twice invites a reader to look for the difference between them.

    Order is preserved rather than sorted: `-I` search order decides which header
    wins when two directories hold the same name, so it is semantic. Keeping the
    FIRST occurrence keeps that answer identical to what the duplicated list
    already produced.
    """
    seen: set[str] = set()
    dirs: list[str] = []
    for f in includes:
        if not (isinstance(f, str) and f.startswith("-I")):
            continue
        d = f[2:]
        if d in seen:
            continue
        seen.add(d)
        dirs.append(d)
    return dirs


def _write_single_plan(
    *,
    ev_path,
    cpp_path,
    out_path,
    kp,
    is_object_only,
    prod_build,
    instance_sources=(),
    instance_directory=None,
) -> None:
    """Does:    publishes `<stem>.plan.json` beside the source file for a `--single` build.
    When:    driver/single_file.compile_file, after the `.cpp` is written.
    Expects: ev_path: the source `.ev` Path. cpp_path: the emitted `.cpp` Path. out_path:
             the binary or object to produce. kp: the kernel paths (include_dirs(),
             link_dir). is_object_only: True for a file compiled to an object, not
             linked. prod_build: the profile. instance_sources: the template instances'
             `.cpp` Paths. instance_directory: their header directory, or None.
    Returns: nothing.
    Mutates: the file system: writes the plan atomically through a `.tmp` file and
             os.replace.
    Fails:   does nothing more when the write raises OSError: the plan is an ADDITION
             to single mode, not a precondition for it.
    Errors:  never.

    Same schema as `module_plan.json` (schema 1) so nothing downstream needs a
    second reader. What differs is only what single mode HAS: one unit, no
    dependencies, no staging, and no manifest — so `manifestBuildFlags` is empty
    rather than absent, because a consumer that iterates it should find nothing,
    not fail to find it.
    """
    import json as _json
    import os as _os

    plan = {
        "schema": 1,
        "module": ev_path.stem,
        "version": "",
        "target": "object" if is_object_only else "executable",
        "isKernel": False,
        "profile": "prod" if prod_build else "dev",
        "single": True,
        "dirs": {"module": str(ev_path.parent), "out": str(ev_path.parent)},
        "sources": {"ev": [str(ev_path)]},
        # The file's own unit, then one per template instance it uses (written
        # under build/ by the emit), named as a module build names its natives.
        "units": [{"src": str(cpp_path), "lang": "cxx", "obj": str(cpp_path.with_suffix(".o"))}]
        + [
            {"src": str(src), "lang": "cxx", "obj": str(src.parent / f"{src.stem}.native.o")}
            for src in instance_sources
        ],
        "output": str(out_path),
        "includeDirs": [str(d) for d in kp.include_dirs()]
        + ([str(instance_directory)] if instance_directory is not None else []),
        "deps": [],
        # No `-o` was passed by the old single-file link, so the binary landed as
        # `a.out` in whatever directory the compiler happened to run from. The
        # plan names the output, which is what stops that.
        "link": {
            "depArgs": [],
            "kernelArgs": [f"-L{kp.link_dir}", "-lENVZN", f"-Wl,-rpath,{kp.link_dir}"],
            "foreignArgs": [],
        },
        "stage": [],
        "emitted": {"headers": []},
        "manifestBuildFlags": {"compiler": [], "linker": []},
        "threadStackBytes": 0,
    }
    try:
        dst = ev_path.with_suffix(".plan.json")
        tmp = ev_path.with_suffix(".plan.json.tmp")
        # `ensure_ascii=False`: the plan is a UTF-8 file, so a non-ASCII
        # character belongs in it literally. The default escapes it as
        # `\uXXXX`, and epm's JsonParser drops unknown escapes silently — the
        # `§` of a constitution ref arrived as the four characters `00a7`.
        # Writing UTF-8 is correct here independently of that parser bug.
        tmp.write_text(_json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _os.replace(tmp, dst)
    except OSError:
        # The plan is an ADDITION to single mode, not a precondition for it.
        # Failing to write it must not fail a build that would otherwise work.
        pass


def _plan_diagnostics() -> dict:
    """Does:    renders the build-step diagnostics, E9028 and E9023, from the CATALOG into
             the plan's `diagnostics` block.
    When:    _write_module_plan, building the plan.
    Expects: nothing.
    Returns: a dict keyed by the code as a string, each entry carrying code, category,
             message, example, corrected and the formatted `see` reference; a code
             missing from the catalog is left out.
    Mutates: nothing.
    Fails:   returns an empty dict when the catalog cannot be imported.
    Errors:  never.

    Only codes a build system can actually raise belong here — today that is
    E9028 (clang rejected the generated C++). The compile and link steps live
    in the build system, not this module, so the code is raised there; taking
    the text from the catalog rather than restating it in epm is what keeps one
    definition of what E9028 says.
    """
    out: dict = {}
    try:
        from compiler.common.diagnostic_messages import ERROR_MESSAGES
    except Exception:
        return out
    # 9028 clang rejected the emitted C++ · 9023 the driver itself is missing.
    # Both are raised by the compile/link steps the build system runs, so
    # without this entry neither could fire from here.
    for _code in (9028, 9023):
        e = ERROR_MESSAGES.get(_code)
        if e is None:
            continue
        out[str(_code)] = {
            "code": _code,
            "category": getattr(e, "category", ""),
            "message": getattr(e, "message", ""),
            "example": getattr(e, "example", "") or "",
            "corrected": getattr(e, "corrected", "") or "",
            # Pre-formatted, so a renderer never has to know the Section-address
            # rule (`I.N` -> `ENVZN_CONSTITUTION.md §I.N`) that ces._format_see
            # owns. One place decides how a constitution ref reads.
            "see": ces._format_see(getattr(e, "constitution", None)),
        }
    return out


def _write_module_plan(
    *,
    out_dir,
    folder,
    manifest,
    resolved,
    ev_files,
    cpp_path,
    obj_path,
    native_cpp_files,
    native_obj_paths,
    include_dirs,
    dep_link,
    kernel_link,
    foreign_link,
    build_flags,
    manifest_flags,
    stage_pairs,
    is_kernel_module,
    prod_build,
) -> None:
    """Does:    publishes `<out_dir>/module_plan.json`: what evc emitted and what it needs.
    When:    driver/module_build.compile_module, on EVERY build, including
             `--emit-only`.
    Expects: out_dir, folder: the output and module directories. manifest: the parsed
             manifest. resolved: (dependency, its folder) pairs in dependency order.
             ev_files: the source files. cpp_path, obj_path: the module's own unit, or
             cpp_path None for none. native_cpp_files, native_obj_paths: the native
             units, paired. include_dirs: bare directories. dep_link, kernel_link,
             foreign_link: link arguments. build_flags: carries `linker`.
             manifest_flags: the compiler flags. stage_pairs: (src, dst) install
             pairs, or None. is_kernel_module, prod_build: flags.
    Returns: nothing.
    Mutates: the file system: writes the plan through a `.tmp` file and os.replace.
    Fails:   does nothing more when writing the plan raises; with
             `EV_PLAN_DEBUG` set, prints why and the traceback to stderr.
    Errors:  never.

    A FILE LIST, not a build decision. It carries no toolchain, no optimization
    level, no platform branch and no `-std=`; those are authored in
    `epm/build-config.json` and resolved by `epm/tools/evbuild.py`. What only the
    compiler can answer is here: which units exist, what language each is, where
    the emitted headers live, and the dependency order (link order is semantic to
    `ld`, so a reordering is a real change).

    `manifestBuildFlags` is passed through VERBATIM and UNRESOLVED — `${VAR}` stays
    a literal string. evc does not know what those mean, and evbuild expands them
    post-hoc under the deny-list.

    Written atomically (temp + os.replace): a `make -j` reader must never see half
    a file. Written on EVERY build, including `--emit-only`, so the emit half is a
    complete front end for a build system to drive.
    """
    import json as _json
    import os as _os

    _stage_pairs = stage_pairs or []

    def _rel(p) -> str:
        """Does:    renders a path for the plan.
        When:    every path the plan publishes.
        Expects: p: a Path or string.
        Returns: `str(p)`, unchanged: the plan publishes the paths as given, not relative.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return str(p)

    # `lang` is the unit's LANGUAGE, and the admissible set is "c" | "cxx" | "ll".
    # Only the first two are produced today; "ll" is documented here, and handled
    # by both builders, ahead of the emitter that will stamp it — so that landing
    # the LLVM backend is a change to what evc WRITES, never a negotiation with
    # the build system about what the word means.
    #
    # It matters that "ll" be stamped rather than inferred from the suffix: an
    # unrecognised lang falls to the C++ arm, which compiles an .ll to a correct
    # object and exits 0 while silently dropping the depfile and overriding the
    # module's target triple with the host's.
    units = []
    if cpp_path is not None:
        units.append({"src": _rel(cpp_path), "lang": "cxx", "obj": _rel(obj_path)})
    for nsrc, nobj in zip(native_cpp_files, native_obj_paths):
        units.append(
            {"src": _rel(nsrc), "lang": "c" if nsrc.suffix == ".c" else "cxx", "obj": _rel(nobj)}
        )

    plan = {
        "schema": 1,
        "module": manifest.name,
        "version": getattr(manifest, "version", ""),
        "target": getattr(manifest, "target", ""),
        "isKernel": bool(is_kernel_module),
        "profile": "prod" if prod_build else "dev",
        "dirs": {"module": _rel(folder), "out": _rel(out_dir)},
        "sources": {"ev": [_rel(p) for p in ev_files]},
        "units": units,
        # The final artifact. Without it a consumer must RECONSTRUCT the name from
        # the module name plus the platform's library shape — which is exactly the
        # flag-construction the plan exists to remove. `_shared_lib_name` already
        # knows it; publish it. (Otherwise epm's dry-run emits a bare
        # `-o libevTest.dylib` because it has nothing else to go on.)
        "output": _rel(
            out_dir
            / (
                _shared_lib_name(manifest.name)
                if getattr(manifest, "target", "") == "shared_library"
                else manifest.name
            )
        ),
        "includeDirs": list(include_dirs),
        "deps": [
            {"name": d.name, "artifactDir": _rel(_dep_artifact_dir(df)), "order": i}
            for i, (d, df) in enumerate(resolved)
        ],
        "link": {
            "depArgs": list(dep_link),
            "kernelArgs": list(kernel_link),
            "foreignArgs": list(foreign_link),
        },
        # Manifest-declared flags only — the module's own plus those merged from
        # its dependencies. Profile flags are deliberately NOT here: they are
        # policy, and they come from build-config.json via evbuild.
        # What `--install` would stage into the libs dir: the interface face
        # (.headers), the body face (.evir), the C++ prelude (.hpp), the library,
        # and the manifest (which carries the buildFlags a consumer inherits).
        # Published so a build system stages the same set without re-deriving it —
        # the kernel's staging is hand-written in the Makefile today and has
        # drifted from this list before.
        "stage": [[_rel(src), _rel(dst)] for src, dst in _stage_pairs] if _stage_pairs else [],
        # The EMITTED header set. Globbed here, after emit, so it is accurate —
        # and it must be PUBLISHED rather than rediscovered, because a build
        # system's own `wildcard` runs at PARSE time, before the compiler has run.
        # On a cold tree that glob is empty and the staging silently omits every
        # header (`lib/ENVZN.hpp` then fails on a missing EV_foreign.hpp
        # during a parallel bootstrap).
        # `_*.hpp`: a template instance's header is emitted and
        # staged like every other; a leading `_` marks a generated instance file.
        # `EV_*.h`: an emitted C header (`EV_cstructs.h`, the STRUCTs that cross a
        # FOREIGN BIND, which the C floor includes too; 6a′) stages like the rest.
        "emitted": {
            "headers": sorted(
                _rel(p)
                for p in list(out_dir.glob("EV_*.hpp"))
                + list(out_dir.glob("EV_*.h"))
                + list(out_dir.glob("_*.hpp"))
            )
        },
        "manifestBuildFlags": {
            "compiler": list(manifest_flags),
            "linker": list(getattr(build_flags, "linker", [])),
        },
        # M5.D: the executable's thread stack size in bytes, 0 when the manifest
        # sets none. A FACT, not a flag: the platform's spelling of "size the main
        # thread" is `platform.mainStackArgs` in epm/build-config.json, which
        # evbuild substitutes and epm applies at the link, as it does sonameArgs.
        "threadStackBytes": int(getattr(manifest, "thread_stack_bytes", None) or 0),
        # The diagnostics the BUILD STEP can raise, published for whoever runs
        # it. That is epm or make, not this compiler — but the
        # catalog stays the single source of truth for what a code says, so the
        # entry travels in the plan rather than being restated in epm. Without
        # this, a clang failure reaches the developer as one raw clang line and
        # E9028 becomes an un-fireable code.
        "diagnostics": _plan_diagnostics(),
    }
    try:
        dst = out_dir / "module_plan.json"
        tmp = out_dir / "module_plan.json.tmp"
        # `ensure_ascii=False`: the plan is a UTF-8 file, so a non-ASCII
        # character belongs in it literally. The default escapes it as
        # `\uXXXX`, and epm's JsonParser drops unknown escapes silently — the
        # `§` of a constitution ref arrived as the four characters `00a7`.
        # Writing UTF-8 is correct here independently of that parser bug.
        tmp.write_text(_json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _os.replace(tmp, dst)
    except Exception as _e:
        # A plan is additive: nothing consumes it yet, and a build must not fail
        # because provenance-of-the-build could not be written. But a SILENT
        # failure is how a plan quietly stops being produced, so set
        # EV_PLAN_DEBUG=1 to see why.
        if _os.environ.get("EV_PLAN_DEBUG"):
            import traceback

            print(f"module_plan: NOT written — {_e}", file=sys.stderr)
            traceback.print_exc()
