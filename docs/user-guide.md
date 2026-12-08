# Envzn User Guide

**Status:** Restructured 2026-12-03 as a tutorial. It follows the path a newcomer walks: install Envzn, set up an editor, build hello world, make a module of your own, test it, use a domain library and build one of your own, and read what the compiler tells you. After that it covers the language itself, the idioms experienced Envzn code follows, and the gotchas. Chapter 8, the language one concept at a time, is being written; until it lands, its section maps each concept to the part of the Constitution that defines it.

*Note for anyone chasing an old reference:* the idioms that stood as §1–§4 are now Chapter 9 (§9.1–§9.4); old §5 (Testing) is Chapter 5; old §6 (Reading a compiler diagnostic) is Chapter 7; old §7 (Working in an editor) is Chapter 2; old §8 (Gotchas) is Chapter 10.

**Authority:** Non-normative. Nothing here constrains a conforming implementation or adds to the language. Where this guide and Article I of the Constitution disagree, **Article I wins.** References of the form `I.J.ii` name the part of the Constitution that decides a rule, so a reader who wants the full statement knows where to find it.

---

## 1. Install Envzn

*Envzn builds from source on macOS and Linux. The whole install is a download and two scripts, and the second script does not report success until it has proven the language works on your machine.*

**a. What you need.** A package manager (Homebrew on macOS, apt on Linux), Python 3.13 or newer, because the compiler is hosted in Python, and a C++20 compiler, because the compiler emits C++ and clang builds it. The networking and regular-expression modules also need OpenSSL 3 and PCRE2. You do not need to gather these first: the first script checks for each of them and offers to install what is missing.

**b. Download.** The download, `envzn-language`, holds the compiler, the kernel, the package manager `epm`, the core modules, the editor files and the examples. The documentation is not in it: it lives on envzn-lang.org. The download opens with the 0.8 release, and it unpacks into a folder named for its version.

```sh
curl -fsSL https://envzn-lang.org/download -o envzn-language.tar.gz
tar xzf envzn-language.tar.gz
cd envzn-language-*
```

**c. Prepare the machine.** `install.sh` builds nothing. It checks each tool by version rather than by presence, because the wrong version of a tool is a more confusing failure than a missing one, and it installs what is missing only after asking you. `--yes` answers in advance; with no terminal attached it declines rather than waiting for an answer that will never come.

```sh
sh install.sh
```

**d. Build, verify and install.** `install2.sh` builds the kernel, `epm` and the core modules, then runs the diagnostics suite, which asks whether this build, on this machine, implements the language. If it does not, the install fails loudly rather than leaving you to discover it later.

```sh
sh install2.sh
```

Along the way it asks you to confirm `ENVZN_ROOT`, the folder you built in. A module of your own, anywhere on disk, finds the kernel and the core modules through it. It also puts `~/.envzn/bin` on your `PATH`. Both settings are recorded in your shell profile, so a terminal that was already open has not read them yet: run the `source` command the script prints at the end, or open a new terminal.

**e. Check the install.**

```sh
evc --version
epm --help
```

`evc` is the compiler and `epm` is the package manager. Day to day you will use `epm`, which calls `evc` for you; a direct `evc` call is for inspecting what the compiler does with a single file.

## 2. Set up your editor

*Diagnostics under the cursor instead of in a terminal. Everything here is a convenience: a program compiles identically with no editor support at all.*

**a. Install.** One command, from the root of the repository:

```sh
./editors/install.sh              # every editor it finds
./editors/install.sh --vim        # or name them: --vim --emacs --vscode
./editors/install.sh --dry-run    # report only, write nothing
```

It never edits a config file you own. Where a change belongs in your own init file, as it does for Emacs, it prints the lines and leaves the editing to you.

**b. What you get.**

| | Vim | Emacs | VS Code / Cursor | CotEditor |
|---|---|---|---|---|
| Syntax highlighting | ✓ | ✓ | ✓ | ✓ |
| Diagnostics (on open and save) | ✓ | ✓ | ✓ | — |
| Hover: the full catalog entry | ✓ | ✓ | ✓ | — |
| Quick fixes | ✓ | ✓ | ✓ | — |
| Outline, go-to-definition | ✓ | ✓ | ✓ | — |
| Completion | `<C-x><C-o>` | ✓ | ✓ | — |

Highlighting is generated from the compiler's own keyword and type tables, so it cannot drift from the language. CotEditor has no language-server client, which is why its column stops at highlighting.

**c. Two prerequisites.** The language server runs the real compiler, so it needs the same Python 3.13 the compiler does, and an installed kernel, which `install2.sh` provides. The installer reports both. Get either wrong and the server does not crash; it declines to analyze anything, which is the confusing failure, and the reason for the check.

**d. Analysis is per module, not per file.** One save analyzes the whole module and reports on every file in it, so an error you introduced in `A.ev` appears while you are looking at `B.ev`. It takes about half a second for a small module and a few seconds for a large one.

**e. When it says "analysis unavailable".** A file outside a module folder, a dependency that has not been built, or a missing kernel: the server names which, and stops. It will not guess, because a file analyzed outside its module reports errors that are not real, and a confident wrong diagnostic costs more than an absent one.

**f. What the editor cannot tell you.** Diagnostics stop where analysis stops. The whole-program memory-safety checks (`E3040` and its family) and the diagnostics raised while emitting code run after the point the editor's analysis reaches, so they appear only in a full build. Build before you trust that a file is clean.

## 3. Hello, world

*The smallest complete module, and what each part of it is for.*

**a. Build and run it.** The repository ships it in `examples/hello`. From the root of the repository:

```sh
epm build examples/hello
examples/hello/build/hello
```

`epm build` compiles the module into its `build/` folder; it does not run it. The second line runs the program, which prints `Hello, world!`.

**b. The program.** `examples/hello/src/HelloWorld.ev`:

```envzn
MODULE hello

CLASS HelloWorld IMPLEMENTS TaskStarter {
    METHOD start() RETURNS STATUS {
        printline("Hello, world!")
        RETURN (SUCCESS)
    }
}
```

`MODULE hello` names the module the file belongs to, and every source file in a module opens with it. A program is a class that implements `TaskStarter`, the kernel interface whose one method, `start`, is where the program begins. `start` returns a `STATUS`: `SUCCESS` when the program did what it set out to do, or a `FAILURE` carrying a message when it did not, and that status becomes the program's exit code. Keywords are uppercase so the structure of a file stands apart from the names you choose; primitive types such as `int32` and `boolean` are the one lowercase exception.

**c. The manifest.** `examples/hello/hello.json` tells `epm` what to build:

```json
{
  "name": "hello",
  "version": "1.0.0",
  "target": "executable",
  "entrypoint": "hello::HelloWorld::start",
  "dependencies": []
}
```

`target` is `executable` for a program and `library` for a module other modules depend on. `entrypoint` names the module, the class and the method where the program starts. The kernel, which holds `String`, the collections, files, concurrency and the rest of the standard library, is never listed as a dependency: every module has it.

**d. The file name is the class name.** A source file is named for the one class, interface, struct or enum it declares, so `HelloWorld.ev` holds `CLASS HelloWorld`. The compiler warns when the two disagree (`W10034`). Chapter 4 covers the few files that hold more than one declaration.

## 4. Your own module

*`epm new` makes a module with the standard layout, a first class and a test suite that already passes. This chapter builds a small module called `inventory`.*

**a. Create it.** Anywhere on disk, outside the repository:

```sh
epm new inventory
cd inventory
epm build
build/inventory
```

`epm new` never writes into a folder that already exists; inside an existing folder, use `epm init`. Pass `--library` to make a module other modules depend on rather than a program.

**b. What it made.**

```text
inventory/
  inventory.json        the manifest
  src/Main.ev           the program's first class, which prints "inventory ok"
  tests/                the test suite, a module of its own (Chapter 5)
    inventoryTest.json
    src/Main.ev
  docs/DESIGN.md        where the module's design is written down
  native/README.md      where hand-written C would go, if the module ever needs it
  README.md
  .gitignore            ignores build/ and tests/build/
```

**c. Add a class.** Make `src/Shelf.ev`:

```envzn-frag
MODULE inventory

CLASS Shelf {
    PRIVATE int64 count

    INIT() {
        .count = 0
    }

    MODIFY METHOD add(int64 n) {
        .count = .count + n
    }

    METHOD total() RETURNS int64 {
        RETURN (.count)
    }
}
```

A field is reached with a dot (`.count`) and a method is called with an arrow (`s->add(3)`). A method may not change its object unless it is declared `MODIFY`, so `total` is read-only by construction and `add` says in its signature that it writes. Then use the class from `src/Main.ev`:

```envzn-frag
MODULE inventory

CLASS Main IMPLEMENTS TaskStarter {
    METHOD start() RETURNS STATUS {
        Shelf s := CREATE()
        s->add(3)
        printline(("$1 items on the shelf")->format(s->total()))
        RETURN (SUCCESS)
    }
}
```

`CREATE()` constructs the object and `:=` moves it into its new owner, `s`. `->format()` fills `$1` with its first argument, converting the number to text for you; there is no `+` on text.

**d. Where declarations live.** A module is the whole folder tree under `src/`, so subfolders by role are a fine way to group a larger module's classes. The file rule from Chapter 3 holds everywhere, with three grouping files for the small declarations that would otherwise scatter across many one-line files (I.N (g)):

- `interfaces.ev` holds `INTERFACE` and `GROUP` declarations. An interface may also have a file of its own, but never shares a file with a class.
- `structs.ev` holds `STRUCT` declarations that several files use.
- `enums.ev` holds `ENUM` declarations that several files use.

A `STRUCT` or `ENUM` that only one class uses may live in that class's file, where it is private to the file. One that appears in a method's parameters or return type belongs in `structs.ev` or `enums.ev`, because every caller of the method has to be able to name it (`E9074`).

**e. Depending on another module.** List it in the manifest. A module that ships with Envzn is found by name through `ENVZN_ROOT`; one of your own is found by path:

```json
"dependencies": [
  { "name": "Json" },
  { "name": "shared", "path": "../shared" }
]
```

Its classes are then named with the module in front, as in `Json::Codec`.

## 5. Testing

*A module's tests are a module of their own, written with the evTest framework, and the suite `epm new` made already passes.*

**a. Build and run the suite.** From the module's folder:

```sh
epm build test
tests/build/inventoryTest
```

`epm build test` builds the module in `./tests`. Its manifest, `tests/inventoryTest.json`, depends on the module it tests by path and on `evTest` by name.

**b. Write a test.** Replace the body of `tests/src/Main.ev` with checks of `Shelf`:

```envzn-frag
MODULE inventoryTest

CLASS Main IMPLEMENTS TaskStarter {
    METHOD start() RETURNS STATUS {
        evTest::TestRunner r := CREATE()
        r->beginSection("Shelf")
        inventory::Shelf s := CREATE()
        r->expectInt("a new shelf is empty", s->total(), 0)
        s->add(3)
        s->add(4)
        r->expectInt("add accumulates", s->total(), 7)
        r->summary()
        IF r->anyFailures() THEN {
            RETURN (FAILURE("inventoryTest had failures"))
        }
        printline("inventoryTest ok")
        RETURN (SUCCESS)
    }
}
```

**c. The checks.** Every `expect` method takes a label first, so a failure says which check it was, and it records the result rather than stopping, so one run reports every failure:

| Method | Checks |
|---|---|
| `expectInt(label, actual, expected)` | two integers are equal |
| `expectBool(label, actual, expected)` | two booleans are equal |
| `expectString(label, actual, expected)` | two strings have the same content |
| `expectFloat(label, actual, expected, tolerance)` | two floats differ by no more than `tolerance` |
| `expectStatusSuccess(label, s)`, `expectStatusFailure`, `expectStatusPartial` | a `STATUS` is the kind expected |
| `expectValid(label, present)` | a value is present (pass `x IS VALID`) |
| `pass(label)`, `fail(label, detail)` | record a result you decided yourself |

`beginSection` groups the checks that follow under a heading, `summary` prints the totals, and `anyFailures` tells `start` which status to return, so the suite's exit code says whether it passed.

**d. Assertions are for the code under test, not for the tests.** The assertion family stops the program at the first failure, which is right when a broken invariant means nothing after it can be trusted, and wrong for a test suite that should report everything. They are a failure category of their own, separate from a recoverable `STATUS` and from a `PANIC`, and `RECOVER` cannot catch them. All three halt without unwinding, so no `CLEANUP` runs over broken state:

- **`ASSERT(cond) => "msg"`** checks during development. It is active in every build except `-prod`, where it is removed entirely and costs nothing.
- **`ASSERT!(cond) => "msg"`** checks an invariant that must hold in production too. It survives `-prod`; the `!` marks an assertion that fires in production.
- **`UNREACHABLE! => "msg"`** marks a branch that cannot happen. The message is optional, and the compiler treats it as the end of the branch, so it satisfies a method that must return a value.

The condition fits on one line and is separated from its message by `=>`. On failure the program writes the message and the failing `file:line` to standard error, and, in a `-debug` build, a snapshot of the variables in scope and a stack trace.

## 6. Domain libraries

*A domain library is a set of Envzn modules for one field of work, shipped as a download of its own beside the base install. This chapter uses one, then builds one of your own.*

**a. What there is.** Three domain libraries ship with Envzn, each with its own download, its own workspace and its own reference pages:

| Download | Modules | Needs |
|---|---|---|
| `envzn-data-science` | `AdvancedMath`, `stats`, `mlearn` | BLAS and LAPACK: Accelerate on macOS, OpenBLAS on Linux |
| `envzn-finance` | `money`, `quant` | nothing beyond the base install |
| `envzn-rdbadapters` | `SQLite`, `ORMapping`, `ORGenerator` | nothing beyond the base install; SQLite's own C source ships inside the download |

A domain library carries no compiler and no kernel of its own. It builds against the base install from Chapter 1, which it finds through `ENVZN_ROOT`.

**b. Download one.** Unpack it beside the base install, and give the folder a name without the version in it, so that the paths your modules use to reach it survive the next update:

```sh
curl -fsSL https://envzn-lang.org/download/data-science -o envzn-data-science.tar.gz
tar xzf envzn-data-science.tar.gz && mv envzn-data-science-* envzn-data-science
cd envzn-data-science
```

**c. Build it.** A domain library is a workspace, a written-down list of the modules it holds, and `epm build` takes the workspace's name:

```sh
epm build data-science
```

When a module names an external library, as `AdvancedMath` does with BLAS, epm finds it on your machine at build time. `epm externals AdvancedMath` shows where it was found and at what version, which is the first thing to check when a build cannot link it.

**d. Read its documentation.** The reference pages ship inside the download, so they work without a network connection: open `docs/html/index.html` in a browser. The same pages are on envzn-lang.org, under [Domain libraries](docs/api/domains/DOMAINS.md).

**e. Use it from your own module.** From your module's folder, add the module you need by its path. epm reads the version from the module's own manifest, so you never type one:

```sh
epm add stats --path ../envzn-data-science/stats
epm build
```

The module's types are then named with the module in front, as in `stats::Normal`. Its own dependencies come with it: `stats` reaches `AdvancedMath` by a path of its own, and epm follows it.

**f. Build a domain library of your own.** When several of your modules belong together, give them a folder and a workspace file. Each module is made the usual way, with `--library` because other modules depend on it:

```sh
mkdir geo && cd geo
epm new shapes --library
epm new projections --library
```

The workspace file, `geo-workspace.json`, sits at the top of the folder and lists its members:

```json
{
  "workspace": "geo",
  "description": "Plane shapes and the map projections built on them.",
  "members": ["shapes", "projections"]
}
```

The members are listed, never discovered, so a scratch folder beside them is never built by accident. A member that uses another names it by path in its manifest, as in Chapter 4:

```json
"dependencies": [
  { "name": "shapes", "path": "../shapes" }
]
```

`epm build geo` builds every member in dependency order, and `epm clean geo` removes what it built. Each member keeps its own test suite, run as in Chapter 5 from inside that member's folder.

**g. Document it as you go.** A `///` comment directly above a type or a method is its documentation, and it is what the reference pages of the shipped domain libraries are generated from:

```envzn-frag
/// The area enclosed by the shape, in the square of its unit.
METHOD area() RETURNS float64
```

The generator that writes those pages is not part of the download yet, so for a library of your own the comments in the source are its documentation for now. Write one for every public type and method, and the pages will follow when the generator ships.

## 7. Reading a compiler diagnostic

*What the compiler tells you when it rejects your code, and what you can do with it.*

**a. The shape.** A rejection points at the offending text, not merely at the line:

```
error [E1174] parse:numeric-literal-malformed: `0x` must be followed by hex digits
  ╭─ src/Main.ev:6:19
6 │         int32 h = 0x
  │                   ^^
  ╰─
  at src/Main.ev:6:19-21
  situation: empty_hex

  Example:    0x   ·   0b   ·   1e   ·   0b1201
  Corrected:  0x1F   ·   0b1011   ·   1.5e-3
  See: ENVZN_CONSTITUTION.md §I.C
```

Read it in this order. The **code** (`E1174`) is a stable identifier you can search for and quote in a bug report. The **frame** shows the offending text with a caret under it. **`Example:`** and **`Corrected:`** teach the shape rather than describe it. **`See:`** names the part of the Constitution that decides the rule. Every code is listed, with its remedy, on the site's diagnostics page.

**b. The caret is a range, not a point.** Where the compiler knows the full extent of the problem, the caret spans it and the location reads as a range, as `6:19-21` does above. Where it knows only where the problem starts, you get a single caret and a plain `6:19`. Both are honest: a one-column caret means the compiler is not claiming an extent it has not established, not that the problem is one character wide.

**c. `help:` is a literal edit.** When a line begins `help:`, the text in backticks is the exact replacement:

```
  help: remove the semicolon
```

Most diagnostics have no `help:` line, and that is expected rather than a gap. A type error or a missing interface method is resolved by a decision only you can make, and there is no substitution that is right in general. Automatic fixes are reserved for the cases where one literal edit always resolves the diagnostic.

**d. No frame?** Nothing is wrong. The frame is drawn only when the compiler can read the source and knows the column, so a diagnostic about a manifest, a module-level rule, or a construct with no single offending token prints its location line alone. The compiler prefers a correct plain message to a confident wrong caret.

**e. Machine-readable output.** `evc --diagnostics=json --diagnostics-out=diags.json <module>` writes every diagnostic in the Language Server Protocol's format: 0-based lines, UTF-16 character offsets, any fix as a text edit, and Envzn's extra fields under `evzn.` in `data`. The document is always written, including `"diagnostics": []` for a clean build, so a tool can tell "compiled clean" from "the compiler died". Prefer `--diagnostics-out` to the default of standard error, because warnings print to standard output and would interleave.

**f. Two flags worth knowing.** `--no-source-frame` prints the bare form, which is useful when piping into a tool that does not render box glyphs. Color is automatic on a terminal and off when piped, and honors `NO_COLOR` and `FORCE_COLOR`.

## 8. The language

*One short chapter per concept, each a readable path into the part of the Constitution that defines it. These chapters are being written; until they land, the Introduction covers the essentials in one pass, and the Constitution parts below hold the full statement.*

| Concept | Constitution |
|---|---|
| Primitives, numeric literals and conversions (`AS`, `INTO`) | I.D.i, I.D.ii, I.D.viii |
| Text: `String`, `ByteBuffer`, their mutable pair and views | I.D.vi, I.D.vii |
| Absence and `EMPTY` | I.D.iv |
| Classes, interfaces, `INIT`, `MODIFY` and inheritance | I.K.i through I.K.vi |
| Ownership, `REFERENCE` and parameter passing | I.I.i, I.I.iv, I.I.vi |
| `STATUS`, `$RETURNED` and recoverable failure | I.M.i |
| `PANIC`, `RECOVER` and `CLEANUP` | I.M.ii, I.I.vii |
| Arrays, collections and iteration | I.J.i, I.J.ii, I.J.iii |
| `STRUCT`, `GROUP`, `ENUM` and `MATCH` | I.J.iv, I.J.v, I.K.viii, I.H.v |
| Generics and template qualifiers | I.K.ix |
| Concurrency: `CONCURRENT`, `PARALLEL`, channels and shared state | I.L |
| Modules, linkage and calling C with `BIND` | I.N |

## 9. Idioms and style

*The shapes experienced Envzn code takes. This is advice, not rule: a program that ignores every word of it is no less correct for doing so, though it will be harder for the next person to read.*

### 9.1 Common language patterns

*The idiomatic way to express recurring tasks, each built entirely from the constructs of Article I.*

**a.** The patterns below are not new rules, but they are the shapes a reader of an Envzn codebase should expect to see, and writing against them is what keeps a codebase legible to the next person.

**b.** For composing text, reach for the `->format()` template of I.F.vi in nearly every case. There is no `+` on `String`: text has no arithmetic, so `"Hello, " + name` is a compile error, just as `"Hello, " - name` would be. Write `("Hello, $1")->format(name)` even for two pieces, because a template keeps the literal text and the inserted values visually separate, allocates once, and reads in a single scan. Text built up in steps goes in a `DynamicString`. `format()` converts its arguments for you, so pass a number, a `boolean` or an enum case directly; an `EMPTY` handle renders as `"EMPTY"`. The four text and binary containers of I.D.vi reach the print surface by different routes. A `String` is passed directly. A `DynamicString` is snapshotted with `toString()` first. A `ByteBuffer` or `DynamicByteBuffer` goes through an explicit conversion: `HexCodec` for a hexadecimal display of opaque bytes, or `ByteBuffer INTO String` for a validated reading as text. Binary data has no canonical text form, so the conversion should name its intent where it is made.

```
String msg := ("Processing item $1 of $2")->format(current, total)

DynamicString d := CREATE()
d->append("partial")
d->append(" message")
printline(d->toString())               // snapshot, then print
```

**c.** For control flow, let a conditional tree that has grown past two or three levels become a `MATCH`; the compiler warns at the same threshold for the same reason. To work with a value that may be `EMPTY`, choose by what the code needs: a full `MATCH` when the present and absent cases call for genuinely different logic, and an `IS VALID` guard when it only needs to branch on presence.

```
MATCH person.middleName {
    WHEN String name: { printline(name) }
    WHEN EMPTY:       { printline("no middle name") }
}
```

**d.** For ownership, let the assignment operator carry the intent: `=` for a fresh value or a literal, `:=` for a move or a clone, `=@` for a non-owning reference. When a value enters a collection, choose the bare mutator to move it and the `*Copy` mutator to keep the source valid, and make that choice deliberately rather than by habit. For a recoverable failure, test a call that can fail with the `IF` form of I.M, and handle a `STATUS` with a `MATCH` when more than one outcome matters. Panic only for a genuine defect or a truly exceptional condition, and let the recoverable vocabulary carry the ordinary outcomes.

```
IF (portString INTO int32) THEN {
    int32 port = $RETURNED          // bind it first: $RETURNED is typeless (I.M.i(c.iii))
    connectToPort(port)
}
ELSE {
    printline($!)
    useDefaultPort()
}
```

**e.** For dispatch over a closed set of related types, a `GROUP` matched with `MATCH` is the idiom. For a closed set of named constants, use an `ENUM`, with an interface when the cases need behavior. For traversal, `FOR IN` over a collection is the default, and the explicit `LOOP` forms are for the cases that genuinely need index tracking or peek-ahead.

**f.** To ask the compiler what a type is, read `IDENTITY(…)` where you need the answer: `IDENTITY(Person).dataFields[i].name`, `IDENTITY(p).kind`. It costs nothing, because the compiler builds each `Identity` once and every `IDENTITY(…)` refers to it, so the read allocates nothing, in a loop or anywhere else, and there is nothing to hoist into a local. `dataFields` lists every data field, private and inherited ones included, each with its `access`; `methods` lists every method, `INIT`, `CLEANUP` and `RESTORE` included (I.K.iii (e)).

```
FOR (int32 i = 0; i < IDENTITY(Person).numberOfDataFields; i++) {
    printline(IDENTITY(Person).dataFields[i].name)
}
```

### 9.2 Reflexes that catch backsliding

*The habits a developer arriving from another language brings, and what Envzn does instead. Each is a compile error rather than a style point, so the compiler will tell you, but knowing them first saves the round trip.*

**a. `.` reaches a data field; `->` calls a method.** They are never interchangeable. A data field or a `NAMESPACE` member is reached with a dot (`p.name`, `Math.PI`, `Math.sqrt(x)`), and a method on a live instance with an arrow (`p->getName()`). Writing `p.getName()`, `p->name` or `Math->sqrt(x)` is an error in each case. The division makes the two kinds of access visible at a glance: a dot never runs code you did not write, and an arrow always might.

**b. There is no `null`, no optional type and no `?` suffix.** Absence is `EMPTY`, a state of a class-typed binding rather than a value it can hold. Primitives, `STATUS`, enums and structs are never `EMPTY` at all. Writing `?` anywhere a type appears is a parse error, so a habit carried from Swift or Kotlin fails immediately rather than quietly.

**c. `==` on a `String` is a compile error.** Use `->equals()` for content. `==` and `!=` are value comparisons on primitives; on a module's own class `==` is rejected, because reference identity is almost never the question being asked.

**d. Methods are read-only by default; mutation is declared.** This is the opposite of C++'s `const`: a method that writes its object's state must say `MODIFY`, and one that does not, cannot. `MODIFY` is contagious upward, since a method calling a `MODIFY` sibling must itself be `MODIFY`, so a mutation deep in a call chain surfaces in the signature of everything above it. That is the point.

**e. There is no `SELF`.** Reach a field with `.field` and call a method with `->method()`; where another language would pass `self`, pass the specific field the callee needs. A builder therefore accumulates through plain `MODIFY` methods that return nothing, called on a named local one line at a time, rather than through chained calls.

**f. The C++ standard library is not available.** `T[]` is the array, `Array[T]` the growable collection, `String` the text type, and the kernel's `Dictionary` family the maps. There is no `std::vector`, no `std::string`, no `std::optional`.

**g. Integer overflow panics; it does not wrap.** A bare `+`, `-` or `*` that overflows raises a `MathError` rather than rolling over silently, in release builds as well as debug ones. When wrapping is what you want, as in a hash, a checksum or a ring buffer, say so with `&+`, `&-` or `&*`. Two exceptions are documented and deliberate: `number` promotes up its ladder rather than panicking, and `decimal128` rounds (I.F.ii (a.iii)).

### 9.3 Layout is part of the grammar

*Envzn has no statement terminator, so the shape of the text carries meaning the compiler enforces. These are the rules that bite first, and they are compile errors rather than style advice.*

**a. A statement ends at a newline.** There is no semicolon, and a stray one is rejected rather than tolerated (`E1026`). The end of the line is the end of the statement, which removes the whole class of missing-semicolon errors along with the character itself.

**b. Two statements may not share a line.** Writing `int32 a = 1  int32 b = 2` is an error, not a warning. The message is unhelpful: it surfaces as a generic `E1009 parse:expression: Unexpected token in expression` pointing at the second statement, so if you get that error on a line that looks fine, count the statements on it.

**c. A newline ends a statement only outside brackets.** Inside an unclosed `(` or `[`, such as a multi-line argument list, a wrapped condition or a long index, a newline is ordinary whitespace and the statement continues, so wrapping a long call across lines needs no continuation character.

**d. Braces do not suppress termination.** Inside `{ … }` every newline ends a statement exactly as it does outside. Braces group; they do not change how statements end.

**e. A one-line block is legal, with exactly one statement in it.** `IF (c) THEN { grade = "A" }` is fine. Two statements separated only by a space before the closing `}` fall under rule b, one-line block or not.

**f. `} ELSE {` is an error after a multi-line block.** A continuation keyword must start its own line when the block it continues spans lines (`E1123`):

```
IF (c) THEN {
    a()
} ELSE {              // ERROR: cuddled after a multi-line block
```
```
IF (c) THEN {
    a()
}
ELSE {                // correct: ELSE begins its own line
```

A one-line block may still cuddle, because there is no multi-line shape for the keyword to hide at the end of.

**g. The one exception is the C-style `FOR` header.** Its three clauses are separated by the only two semicolons the language admits outside a template qualifier, and the whole header must occupy a single line.

**h. A brace that starts a statement always opens a block.** Envzn has no set literal, so `{x}` or `{a, b}` on its own line is a block holding a bare expression, and a bare expression is not a statement. Build a set with `CREATE Set[...]` and its methods.

**i. A multi-line string uses the `/"` delimiter** (`E8009`), not a plain quote carried across lines.

### 9.4 Naming

**a.** Consistency across a codebase is itself a readability feature. A type (a class, interface, struct, group or enum) is named in PascalCase, with an acronym treated as one word, so `JsonParser` rather than `JSONParser`. A method, a field or a local variable is named in camelCase, a method preferring an action verb and a boolean query reading as a yes-or-no question. A name is descriptive rather than abbreviated; the language itself declined several abbreviations (`boolean` is never `bool`), and the names you choose should hold the same line. `envzn lint` reports names that stray from these conventions without blocking a build.

## 10. Gotchas worth knowing before they bite

*Each of these has cost someone real time. They are not defects, since every one follows from a rule elsewhere in the language, but the rule and the symptom can be far apart.*

**a. A `T[]` has no `append`.** `append` and `appendCopy` are methods on the `Array[T]` class; a bare `T[]` is storage. You extend one by writing at its length, `arr[arr.length] := value`, where an index equal to the current length extends the array by one and an index in range replaces. Use `:=` for class and `String` elements and `=` for primitives, and reach for `Array[T]` when you want the richer surface.

**b. Prefer `T[N]` whenever N is known.** A fixed-size array declares N slots inline in the object, already initialized: no `CREATE`, no heap allocation and no loop to clear it, because every numeric primitive defaults to zero. The saving is real; one kernel scan went from 553 ms to 81 ms by changing a growable `int32[]` field to `int32[256]` and deleting the loop that cleared it. Two consequences to write around: whole-array `:=` onto a fixed array is an error, so build it in place, and `T[N]` and `T[]` are distinct types that do not assign to each other.

**c. An N-D array of objects is not initialized.** `float64[m,n]` arrives zeroed, but `String[m,n]` does not, and reading a slot you never wrote is a segfault with no diagnostic. Fill it before any read.

**d. A view must not outlive what it borrows.** `StringView` and `ByteBufferView` borrow rather than copy, so storing one in a field or returning it is a compile error. A view over a parameter may be returned, because that storage belongs to the caller and outlives the call.

**e. `IS VALID` on a `String` or `ByteBuffer` is a compile error.** Those types are always present (an empty one is `""`, not absent), so the test could never be false. Ask about content with `->isEmpty()` instead. The same error covers `REFERENCE`, primitives, `STATUS`, enums and structs, each of which is likewise always present.

**f. Dictionaries are held through the interface.** `Dictionary[K,V,H]` is an interface with several implementations behind it, chosen for the shape of your keys: a general-purpose chained hash, an ordered red-black tree, a SipHash variant that resists collision attacks, and fast tiers for dense integer and byte-string keys. Hold the interface, construct the implementation.

**g. One new typed variable per assignment line, and no shadowing.** Declare the others first. A name already in scope may not be declared again, not even in an inner block.
