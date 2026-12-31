# EPM0702 — not reached by any case

**Site:** `epm/src/Packager.ev`, `Packager.shipLibraries` — a dependency the resolver found
(`d.found`) has neither `<dep>/build/<lib>` nor `<dep>/<lib>`.

**To reach it:** `epm package` on an executable whose dependency builds no library — an
executable dependency (`"target": "executable"` builds `build/<name>`, never `lib<name>.dylib`).

**Why no case:** evc stops first in every form a case can take without building a dependency.
Probed with `bin/evc <module> --emit-only` (2026-12-18):

- a sibling `"path": "../tool"` outside the Envzn checkout is **E9053**
  (`_reject_escaping_dep_path`, `bin/compiler/driver/dependencies.py`: outside the module, the
  library directory, the project and the parent module);
- `"path": "tool"` inside the module, not yet built, is **E9018** (`load_transitive_sidecars`,
  `bin/compiler/driver/sidecars.py`: the dependency has no `.evir`).

**Not verified:** whether `epm package` gets past E9018 by building the executable dependency
first, and then reaches EPM0702. That needs a build of a module with a dependency, which stages
the dependency's binary into the checkout's `bin/` (`module_build.py`: an executable stages to
`<libs>/../bin`), so no case here may run it.
