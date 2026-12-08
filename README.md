# Envzn

**Envzn** (pronounced *"envision"*) is an ahead-of-time (AOT) compiled, statically typed,
object-oriented language for building robust application software. Source files use the
**`.ev`** extension; the compiler is **`evc`**, and **`epm`** is the package manager that
manages builds and dependencies.

**→ [envzn-lang.org](https://envzn-lang.org)** — the introduction, the language
specification, and the full API documentation.

> **Envzn is version 0.8 — a beta.** This repository is published so the work can be read
> and built, not because the language is finished.
>
> Developers should consider this language as still in-development, and despite the extensive
> and many test harnesses, the compiler has defects and so should be considered a beta
> product. Expect rough edges, expect things to move, and please do not build anything you
> care about on it yet.

`0.8.<build>` is the version of the language **package as a whole**. Every component inside
carries its own version and they move independently — the compiler, the EvIR, the kernel and
each module. [What is in this release](https://envzn-lang.org/release) lists them.

Module manifests also carry a `language_version` of `2.0`. That is an *edition* marker, in
the sense Rust means by `edition = "2021"` — which level of the language a module is written
against. It is not a maturity claim and is unrelated to the version above.

## Build it

Envzn builds from source. There are no prebuilt binaries.

**Three steps.**

```sh
git clone https://github.com/brianhaughton07/envzn-language.git
cd envzn-language
sh install.sh      # 1. prepare this machine
sh install2.sh     # 2. build, verify, install
```

**`install.sh` prepares the machine and builds nothing.** It **probes** the toolchain by
version rather than by presence, and **acquires** what is missing after asking you first.
Nothing is downloaded without your consent; `--yes` answers in advance, and with no terminal
attached it declines rather than hanging. It finishes by writing down what it found, so the
second step never has to guess.

**`install2.sh` builds what is already here**, and runs exactly three commands:

```sh
make bootstrap                    # the toolchain: kernel, Networking, epm
epm build envzn                   # the packages
bin/run_diagnostics.sh --level 1  # prove the LANGUAGE works on this machine
```

The two are separate because they fail for different reasons and are re-run under different
circumstances — prerequisites are acquired once, a build is run many times.

That third command is the one that matters, and it is why `install2.sh` exists rather than a
success message. `evc --version` proves a process starts and exits 0; it does not prove the
language works. An earlier version of this installer passed exactly that check having
compiled nothing at all and installed zero files. The diagnostics suite asks the question a
version string cannot: does **this** build, on **this** machine, implement the language? If
it does not, the install fails loudly rather than leaving you to discover it later.

What it needs, and will offer to install for you:

| | Why |
|---|---|
| A package manager | Homebrew on macOS, apt on Linux. If Homebrew is absent it is fetched with `curl` from brew.sh, after asking. |
| Python 3.13+ | The compiler is Python-hosted. macOS ships 3.9, which is too old. |
| A C++20 compiler | LLVM 22 (`clang`, `clang++`, `llc` and `opt`, taken as one coherent set) if it is present; otherwise Apple clang 21 from the Xcode Command Line Tools, which is all the C++ backend needs. LLVM 22 is offered only when neither is usable. |
| OpenSSL 3, PCRE2 | Networking needs TLS; Regex needs PCRE2. Declared by the modules that need them, not hardcoded by the installer. |

`install2.sh` also asks you to confirm `ENVZN_ROOT`, the folder you built in. A project of your own,
elsewhere on disk, finds the standard modules and the toolchain through it. Enter accepts the folder it
proposes; `--root <dir>` sets it without asking. It is recorded in your shell profile.

`install2.sh` also puts `~/.envzn/bin` on your `PATH`, in the same shell profile. A terminal that
was already open when it ran has not read that file yet: run the `source` command it prints at the end,
or open a new terminal. Then:

```sh
evc --version
epm --help
```

**Platforms:** macOS and Linux. Verified from a fresh clone on macOS and Ubuntu 26.04; `install.sh` also
knows Debian, Fedora (and RHEL-family) and FreeBSD, whose paths are written but not yet run on a real
machine. Windows is not a target; use WSL, which is Linux.

### Building by hand

```sh
make bootstrap                    # kernel, Networking, epm — the closure epm cannot build, since it links them
epm build envzn                   # every module in envzn-workspace.json
bin/run_diagnostics.sh --level 1  # the language self-check (levels ASCEND into depth: 1 is the quickest)
```

`evc` is **not** invoked directly. It currently emits C++ and nothing else; compiling and
linking that output belongs to `make`, through a `build/platform.mk` the Makefile generates
for your machine. Direct `evc` is for inspection — `--emit-only`, `--dump-ast`.

## What is here

| | |
|---|---|
| `bin/` | The canonical compiler, Python-hosted |
| `kernel/` | The kernel — Envzn source in `src/`, hand-written C/C++ in `native/` |
| `epm/` | The package manager |
| `Json/` `Logger/` `Networking/` `Regex/` `Data/` `mda/` `evTest/` | The standard library |
| `docs/` | The specification, the IR spec, and the user guide |
| `editors/` | Syntax grammars for VS Code, Vim, Emacs and CotEditor |

Specialised modules live in their own repositories and are fetched with `epm install` —
`envzn-data-science`, `envzn-finance`, `envzn-rdbadapters`.

## A note on how this repository is maintained

**This repository is a derived view.** Everything is authored, built and tested in a single
private tree and promoted here as a unit, so that a compiler change and the module
exercising it land together and are tested together. A file edited here would be overwritten
by the next promote.

That has a consequence worth stating plainly: **issues are open here, and pull requests are
not.** It is not indifference — it is that there is no path for a change made here to reach
the tree it would have to be made in, and accepting patches that quietly vanish would be
worse than declining them. A defect, a fix you would like made, or a rule you think is wrong
goes in an [issue](https://github.com/brianhaughton07/envzn-language/issues); this is the
one tracker for every Envzn repository. [CONTRIBUTING.md](CONTRIBUTING.md) says what to
include and what happens next.

## Attribution

The design of Envzn is mine: the type system, the memory model, the specification, and every
decision the language rests on. The implementation was written with an AI coding assistant —
Claude — used throughout as a working tool: writing and refactoring compiler code against
decisions I had already made, generating tests, and drafting documentation that I edited
afterwards. I thoroughly walked (and continue to frequently do so) the generated code to
review it and improve it and make sure it meets my personal standards (honestly some parts
still do not). Claude did not decide what the language is. While Claude was performing these
tasks for me, I constantly had to oversee the work, redirect, correct, and guide the
implementation. Further, the constitution it implements was written before most of the code
that implements it. I felt that saying so plainly seems better than leaving a reader to
wonder.

## Licence

MIT. See [LICENSE](LICENSE), which also carries the third-party notices — Envzn's
float-formatting derives from [Ryu](https://github.com/ulfjack/ryu) (Boost-1.0), and the
SQLite adapter from SQLiteC++ (MIT).

Copyright © 2026 The Data Science Group, LLC.
