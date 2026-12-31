# Envzn

**Envzn** (pronounced *"envision"*) is a readable systems language: ahead-of-time compiled,
statically typed and object-oriented, built so that application software can be fast and
memory-safe while the code stays readable to a developer who did not write it. Source files use
the **`.ev`** extension, the compiler is **`evc`**, and **`epm`** is the package manager that
manages builds and dependencies.

> **Envzn is version 0.8.1 - beta 2.** The compiler has known defects despite its many test
> harnesses, so expect rough edges and expect things to move, and please do not build anything
> you care about on it yet.

**[envzn-lang.org](https://envzn-lang.org)** holds the documentation: the
[User Guide](https://envzn-lang.org/guide), the [standard library](https://envzn-lang.org/library),
the [domain libraries](https://envzn-lang.org/domains), the language specification, and
[what is in this release](https://envzn-lang.org/release).

## What you need first

Envzn ships as source, and you build it on your own machine. `install.sh` checks for each of
these and offers to install what is missing, after asking you first.

| | Why |
|---|---|
| macOS or Linux | Verified on macOS and Ubuntu 26.04. Windows is not a target; use WSL, which is Linux. |
| A package manager | Homebrew on macOS, apt on Linux. |
| Python 3.13+ | The compiler is Python-hosted. macOS ships 3.9, which is too old. |
| A C++20 compiler | Apple clang from the Xcode Command Line Tools, or LLVM 22. |
| OpenSSL 3, PCRE2 | Networking needs TLS, and Regex needs PCRE2. |

## Download it

From envzn-lang.org, which serves the newest version without this repository's documentation:

```sh
curl -fsSL https://envzn-lang.org/download -o envzn-language.tar.gz
tar xzf envzn-language.tar.gz && cd envzn-language-*
```

Or clone this repository:

```sh
git clone https://github.com/brianhaughton07/envzn-language.git
cd envzn-language
```

[envzn-lang.org/downloads](https://envzn-lang.org/downloads) lists every version, including the
domain libraries (data-science, finance and rdbadapters), with a SHA-256 for each download.

## Build it

```sh
sh install.sh      # 1. prepare this machine; builds nothing
sh install2.sh     # 2. build, verify, install
```

`install.sh` finds the toolchain by version, installs what is missing once you agree, and writes
down what it found so the second step does not have to guess. `install2.sh` builds the toolchain
and the standard library, then runs the language's diagnostics suite, because a compiler that
starts is not proof that the language works on this machine. It also asks you to confirm
`ENVZN_ROOT`, the folder you built in, and puts `~/.envzn/bin` on your `PATH`. Open a new
terminal (or run the `source` command it prints), then:

```sh
evc --version
epm --help
```

The [User Guide](https://envzn-lang.org/guide) takes it from there: hello world, a module of your
own, and its tests.

## Report a defect

Open an issue with the [defect form](https://github.com/brianhaughton07/envzn-language/issues/new?template=defect.yml).
Include the commands you ran, the exact output, your platform, and the `version` from your
build's `buildinfo.json`. This tracker serves every Envzn repository, the domain libraries
included.

## How this repository is maintained

**This repository is a derived view.** Everything is authored, built and tested in a single
private tree and promoted here as a unit, so that a compiler change and the module exercising it
land together and are tested together. A file edited here would be overwritten by the next
promote. That is why **issues are open here and pull requests are not**: there is no path for a
change made here to reach the tree it would have to be made in, and accepting patches that
quietly vanish would be worse than declining them. A defect, a fix you would like made, or a rule
you think is wrong goes in an [issue](https://github.com/brianhaughton07/envzn-language/issues).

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

## License

MIT. See [LICENSE](LICENSE), which also carries the third-party notices: Envzn's
float-formatting derives from [Ryu](https://github.com/ulfjack/ryu) (Boost-1.0), and the
SQLite adapter from SQLiteC++ (MIT).

Copyright © 2026 The Data Science Group, LLC.
