# `diagnostics` — does this build implement the language?

This suite answers a different question from every other test corpus in the
repository, and the difference is the whole reason it exists.

`smokes/`, `negatives/`, `bin/golden/` and `compiler-battery/` ask **"did my
change break the language?"** They are regression tests for compiler
development, they run against a tree the compiler author controls, and they are
good at it.

The diagnostics ask **"does this build, on *this machine*, implement the
language?"** A stranger's Mac will not reintroduce a bug fixed in the emitter.
It will have a different clang, a different architecture, a different libc, a
different filesystem — and that is the axis nothing else here covers.

The need is concrete: the distribution is build-from-source, and an installer
that declares success on `evc --version` has proved that a binary links, not
that the language works. During Phase 0 an install reported success having
compiled nothing at all.

## Running it

```sh
bin/run_diagnostics.sh --level 1               # functional: does the language run here at all?
bin/run_diagnostics.sh --level 2               # core: level 1, then the daily semantics
bin/run_diagnostics.sh --level 2 --clause I.K  # level 2 narrowed to one part of Article I
bin/run_diagnostics.sh --level 3               # surface: levels 1 and 2, then every documented rule
```

**Levels ascend into depth: level 1 is the QUICKEST, not the most thorough.**
This inverts the Star Trek convention, so it is restated wherever levels appear.
Levels are cumulative: `--level 2` runs level 1 first.

- **Level 1** is the *functional* tier — the load-bearing surface, sampled. Its
  budget is under 60 seconds including the build.
- **Level 2** is the *core* tier, `diagnostics/core/`: do the semantics an ordinary
  program leans on daily hold? Its budget is under 2 minutes including the build.
  A warm run, where nothing changed since the last build, takes a few seconds,
  because `epm` skips the builds.

- **Level 3** is the *surface* tier, `diagnostics/surface/`: does every rule the
  constitution states hold, one case each? It is being built
  (`docs/specifications-drafted/diagnostics-level3-build-plan.md`); its budget is
  under 5 minutes, build included, for levels 1–3 together.

- **Level 4** is the *exhaustive* tier, `diagnostics/exhaustive/`: boundary values at
  each width and the conversion pairs. `--level 4` runs levels 1–4.
- **Level 5** is *robustness*, `diagnostics/robustness/`: huge inputs, growth bounds
  and termination. `--level 5` runs levels 1–4 first, then level 5; no lower level
  includes it. It measures cost, not correctness. A green level 5 says the measured operations grow as their
  documented `Cost:` lines say, and nothing more.

## Level 2: `diagnostics/core/`

One module, built through `evTest`, filed by clause. Each `I_<section>_<topic>.ev`
holds one clause class (`I_K_classes.ev` holds `CoreIKClasses`), and each case is a
method named `core_<clause>_<name>`, called by name from `src/Main.ev`:

- **Sample cases**, written from the constitution: one check of each thing an
  ordinary program does on most days.
- **Ported smokes**, named `core_<clause>_<formerSmoke>`. The smokes the
  consolidation plan sends to level 2 were moved here with every check they had;
  `docs/specifications-drafted/smoke-migration.tsv` records where each one went
  and how many checks it carries.

A case's first section names its clause, and a ported case's names its former
smoke, so a failure says where to look without opening the source. `--clause`
passes the clause to the binary (`core I.K`), which runs the clause classes inside
it, matching at a dot: `I.D.i` does not run `I.D.iv`. A clause with no cases fails
the run rather than passing a run of nothing.

**Envzn cannot list a class's methods**, so a case that nobody calls would never
run while the suite reported green. `run_diagnostics.sh` therefore lints every tier
module before it builds: each `<tier>_` method is called exactly once from
`Main.ev`, `Main.ev` calls none that does not exist, no method carries another
tier's prefix, and the clause in every name is a real heading of
`ENVZN_CONSTITUTION.md`.

**No must-reject cases.** The diagnostics are positive tests. Whether a program is
rejected, and with which code, belongs to `compiler-battery/`.

## Singular vs plural

- **"a diagnostic"** is an `E####` message the compiler emits. That meaning is
  unchanged, and `bin/run_diagnostic_protocol.sh` (singular) is the promote gate
  that polices how those messages are formed.
- **"the diagnostics"** are this suite.

The plural is what keeps the two apart in a folder where "diagnostic" already
names five things.

## Two binaries at level 1, and both must pass

| Binary | Depends on | Why |
|---|---|---|
| `diagnostics` | **nothing** | Reports whether the language works here |
| `diagnostics/evtestcheck` | `evTest` | Reports whether the test substrate is honest |

Level 1 stands alone deliberately. It cannot route "does the language work?"
through a module that might itself be broken, or an `evTest` fault would read as
a language fault.

**The split buys attribution, not exoneration.** Every level above 1 runs
through `evTest::TestRunner`, so if `evtestcheck` fails, the entire ladder above
the functional tier is unavailable — the installation is broken whatever the
other cases say. `run_diagnostics.sh` fails if **either** binary fails.

`evtestcheck` deliberately records one failure and prints a `FAIL` line, because
a runner that silently swallowed a failure would keep every higher level green
forever. It announces that line before printing it.

## The three authoring rules

Every case is written **from the constitution, never from the compiler**, and
cites the clause it exercises.

1. **No reading emitted C++** — no `--emit-only`, no grepping `_ev_*`, no
   dependency on `bin/golden/`.
2. **Assert only observable behaviour** — program output, exit status, `STATUS`
   values, panics caught by `RECOVER`.
3. **Never assert on diagnostic TEXT.** Whether a program is *rejected* is a
   language property the constitution defines; the *message* is implementation
   detail.

Rule 3 is the seam where a language test quietly becomes a compiler test, so
`run_diagnostics.sh` carries a corpus lint that fails the run before building.
It strips comments first — this file and the suite header both explain the rules
by naming them, and a naive grep would flag the explanation.

## What is in scope

> **If a language CONSTRUCT lowers to it, or the constitution SPECIFIES it, it
> is IN. A kernel type the constitution never names is OUT.**

So `String`, `T[]`, `Array[T]`, `STATUS`, pipe-XOR, `"$1"->format()`, `FOR IN`,
`CLEANUP`, `WHEN K IMPLEMENTS` and overflow-PANIC are in: a program reaches them
through syntax. A type the constitution specifies is in too, at the level of the
clause that specifies it. That covers the collections (I.J.ii), `Channel` (I.L.iii),
`MessageBroker` (I.L.iv), `WorkerPool` (I.L.vi), and the library surface I.O
describes, `DateTime` and `Path` among them.

What stays out is kernel machinery no clause names, such as the hashers, the codecs
and the iterators' internal helpers. It belongs to `kernel/tests/`. A behaviour is
asserted in one suite only: two suites asserting the same thing means the weaker one
rots.

## What a green level licenses you to say

A green **level 1** licenses only this: **the language runs on this machine, and
its load-bearing surface behaves as the constitution says.** A green **level 2**
adds: **the semantics a program leans on daily hold here.**

Not that the compiler is correct. Not that the standard library is complete.
Not that the program you are about to write will work. It is a smoke test for an
installation, and it should be described in exactly those words.

## Design

`docs/specifications-drafted/diagnostics-suite-design.md` — the tier map, the
level selectors, the case-naming scheme, and the allocation of all 16 sections
and 59 parts of Article I across the four tiers.
`docs/specifications-drafted/diagnostics-levels-2-3-design.md` — levels 2 and 3:
the case shape, the driver lint, and the clause allocation.
`docs/specifications-drafted/diagnostics-level2-build-plan.md` — how level 2 was
built, what it found, and its measured build times.

## Level 3: `diagnostics/surface/`

Built the way level 2 is: one module through `evTest`, one clause class per
`I_<section>_<topic>.ev` file (`I_C_lexical.ev` holds `SurfIC`), and one method per
case, named `surf_<clause>_<name>` and called once from `src/Main.ev`. The same
lint runs on it, so a `surf_` method in `core/`, or a `core_` method in `surface/`,
fails the run before anything is built.

It has one dependency besides `evTest`: `surface/linkpeer/`, a small library that
exists only to be the other module in the I.N cases. It holds a `PUBLIC` class, an
`INTERNAL` one, a `HIDDEN` implementation behind an interface, and a namespace with
a constant and functions to `ALIAS`.

`--clause` reaches both tiers at level 3; a clause has to match a case in one of
them.

