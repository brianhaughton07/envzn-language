# Envzn 0.8.1 - beta 2 — release notes, December 31, 2026

This release covers the work since the December 8 preview. The largest change is in how a program ends. An Envzn program now always attempts a graceful exit, even after a PANIC, and waits for its threads before the process ends, rather than tearing the process down while worker threads are still running. Concurrency is held to stricter rules, so a task can no longer touch a name that changes or ends before the task joins. The Json module has been rebuilt around a single tokenizer and is substantially faster, and epm now reads and writes every JSON file through it. epm's errors now follow the same catalogued form as the compiler's.

## New features

### The language and the compiler
- **Graceful exit on PANIC.** A panic on any thread starts an orderly stop instead of ending the process. Kernel waits notice the stop, every join completes, and the program reports the first failure once, at the end, with its exit code. If threads are still running when the stop deadline passes, the program writes its reason and ends cleanly. The deadline defaults to five seconds and is set with `EV_STOP_DEADLINE_MS`.
- **`ProgramStop`.** A new kernel error carries a stop through Envzn code. A `RECOVER` for an error type cannot catch it, so a stop cannot be swallowed.
- **Kernel globals are never torn down at exit.** Kernel singletons and shared statics register no destructor, so a thread that is still running can never read a global that has already been destroyed.
- **Stricter rules for tasks.** A `PARALLEL` or `CONCURRENT` task may no longer do any of these to a name the parent can see:
    - store into it;
    - step it with `++` or `--`;
    - move out of it;
    - lend it mutably;
    - rebind a `Mutex` or `Channel` it names.

    A task that uses a name ending before the task joins is refused; loop counters, `FOR ... IN` bindings and block locals are all examples. A task body is `VOID`: a bare `RETURN` ends the task, and `RETURN (value)`, `BREAK`, `CONTINUE` and a `PARALLEL` nested directly inside a `PARALLEL` are compile errors.
- **A failing task does not cancel its siblings.** Every task runs to completion, and then the first failure is raised. The constitution now states this rule.
- **A `CONCURRENT` body joins its tasks before its locals are freed**, including when the body panics.
- **Lambdas take their signature from where they are passed.** A lambda literal's parameter and return types come from the `LAMBDA` parameter it is given. Its result must be exactly the type owed, with no silent widening, and a bare literal takes the owed type.
- **Options classes can tell whether an option was given.** `given(name)` distinguishes an option that was left out from one given with its default value.
- **Command-line mistakes read like compiler diagnostics.** A program whose entry takes options reports a bad command line as follows:
    - a headline;
    - the command as typed;
    - a "did you mean" for a near miss;
    - the command to type instead.

    The full usage is no longer printed under the error.
- **`INTERNAL VALUE CLASS`** is accepted.
- **`++` and `--` are overflow-checked** exactly as `+ 1` and `- 1` are, unless the compiler proves the step safe. `i++`, `++i` and `i = i + 1` are now one rule wherever the compiler checks for writers and read-only names.
- **String literals cost nothing when lent.** A string literal passed to a parameter that only reads it is one shared, built-once value, not a new string built and freed on every call. No source change is needed.
- **New compile-time refusals for memory safety.** The compiler now refuses each of these:
    - reading a `REFERENCE` field before it is bound on every `INIT` path;
    - binding a `SHARED MUTABLE REFERENCE` field outside its own class's `INIT`;
    - replacing or clearing a sibling that a `REFERENCE` field is bound into;
    - passing a place together with an overlapping place that the call writes;
    - `DUPLICATE` of an `opaque`, which is move-only;
    - copying a class that declares no `clone`;
    - a `FOREIGN BIND` that returns a C struct by value (use an out-parameter).
- **A `FOREIGN BIND` may return `Dictionary[String, String, H]`.** It crosses as a string array and is rebuilt as a dictionary at the call.

### The kernel
- **`NativeArray.appendWindow(other, off, n)`** appends a window of another array: one memory copy for primitive elements.
- **SIMD byte search.** `ByteBufferView.find_first_of` and `find_first_not_of` now scan 16 bytes at a time.
- **`TextMatch.closest`** finds the nearest known name for "did you mean" suggestions.

### Json
- **One tokenizer for pull and push parsing.** The two readers are held to the same errors.
- **Faster.** On the JSON benchmark, a full parse, serialize and re-parse through the public surface runs at about 1.3 times C. The codec benchmark fell from about 3.7 times C to 2.0 times C.
- **Pretty-printed output** (`JsonWriter(PRETTY)`).
- **Ordered member access.** `DataValue.memberKey` and `member` walk an object's members in the order they were written.

### epm
- **Every JSON file goes through the Json module.** epm reads and writes its manifests, lock file and settings through it, and a manifest rewrite keeps members epm does not know about.
- **Catalogued errors.** Every error epm can report has a code, a short headline, an example, a fix and a reference to the documentation. A test proves each one.
- **Did-you-mean suggestions** for module folders, dependencies, workspace names, tags and manifest values.
- **Consistent exit codes.** A command-line mistake exits 2 and every other error exits 1. Several commands that used to exit 0 after an error now exit 1.
- **`epm selftest catalog`** checks the error catalog.
- **New README sections:** "Creating a module", "The toolchain is make's" and "Finding the compiler".
- **The toolchain builds with GNU make 4.3 or later** (`gmake` on macOS). The kernel, Networking, Json and epm are built by make, and epm uses them as staged.

### Documentation
- **One documentation standard.** Every class, field and method in these modules is documented to the same standard: evTest, Json, Networking, epm, Logger, Data, mda, Regex, the diagnostics suite, SQLite, ORMapping and ORGenerator. Each method states what it expects, returns, costs and how it fails.
- **The constitution** now states the rules introduced in this release: graceful exit, tasks and joins, reference fields, call-boundary aliasing, and the order in which arrays release their elements.

## Changes that may affect existing code
- **Declared column types in Data fail on a bad cell.** A column declared `NUMBER`, `BOOL` or another type now fails the read when a cell is not of that type, naming the column, row and cell. It no longer stores a null.
- **Three methods now return a `STATUS`:** `WebSocketSession.close`, `DataFrame.renamed` and `FrameBuilder.addColumn`.
- **`ByteBuffer.concat` is withdrawn**, as `String`'s concatenation already was. Build bytes in a `DynamicByteBuffer`.
- **`SecureHttpClient` is HTTPS-only.** Use `PlainHttpClient` for `http:`.
- **`NetworkError` is declared only by Networking.** The kernel no longer declares one.
- **Programs that the compiler now refuses** — see "New compile-time refusals" above. Each one reports a located diagnostic with a fix.

## Defects fixed

### Compiler and memory safety
- A task reading a loop variable that had gone: now refused
- Two tasks writing or rebinding the same captured local: now refused
- A task moving an owned value out of its parent's frame: now refused
- `RETURN` inside a task losing its value and leaving the current task dangling: now refused
- `BREAK` or `CONTINUE` inside a task reaching the C++ compiler: now refused with a diagnostic
- A `PARALLEL` nested directly inside a `PARALLEL` spawning unlocked from another thread: now refused
- A panic in a `CONCURRENT` body freeing locals its tasks still used: the body now joins first
- A panic on a worker thread ending the process while other threads ran: replaced by a graceful stop
- A late-starting thread crashing on a destroyed global: globals are no longer destroyed at exit
- `RECOVER` with a qualified error type catching every error: now judged by its resolved type
- A method call on a type-parameter receiver typed as a borrow rather than an owned result: corrected
- A `REFERENCE` field read before it was bound on every `INIT` path: now refused
- A `=@` into another object's `REFERENCE` field going unrecorded: the source is now held
- A field store below a borrowed place freeing what a holder still read: now checked
- An `INIT` binding a caller's holder that could outlive its referent: now refused
- `x.f := CREATE C(x.f.y)` freeing what the new object refers to: now held
- A `SHARED MUTABLE REFERENCE` field bound outside `INIT` reaching the C++ compiler: now refused
- A reference rebound below itself tracked under a stale key: re-rooted
- A sibling locked by a `REFERENCE` field being replaced or cleared: now refused
- A panic leaving an `INIT` leaking the half-built object: released, and the rule is written down
- A call passing a place beside a place it writes: overlap now refused
- `RETURN` of a class field skipping the class's own `clone`: now calls it
- `++` and `--` skipping the overflow check: now checked
- `i++` on a loop index escaping the read-only check: now refused like the assignment
- A hoisted bounds check reading past the end of an array in a `WHILE` loop: hoisting now stops at the first increment
- Two increments in one loop iteration overflowing unchecked: the proof now requires exactly one
- A `STATUS` match arm's bound message being read after it was moved: now tracked as a move
- Copying a class that declares no `clone`: now a compile error
- Binding several names to one `$RETURNED` slot reaching the C++ compiler: now a diagnostic
- A move out of a `RECOVER` binding or through an interface going unseen: now checked
- A `FOREIGN_TYPE` reusing a kernel type's name reported with no location: now reported at the binding
- An undecidable overload stopping the build with no source line: resolved by argument count, or reported at the call
- A `CONSTANT` string read inside a conversion operator emitting code that would not compile: now copied
- A string literal built and freed on every call where it was only lent: now shared
- A lambda's locals leaking into the enclosing scope: now contained

### Networking
- A repeated `Content-Length` accepted when its value matched: now refused
- TLS setup results going unchecked: every call is now checked
- An interim `1xx` response taken as the final response: now skipped
- Chunked bodies read loosely: one strict parser, with overflow and truncation caught
- Header names and values not validated: names must be tokens, and values may not carry CR, LF or NUL
- `SecureHttpClient` following a downgrade redirect: now refused
- `POST` and `PATCH` retried after data was sent: now retried only when nothing was sent
- A poll error reported as a timeout: now re-polled or reported as the real error
- A WebSocket close reason split mid-character: now cut at a UTF-8 boundary
- A refused connection leaking its admission or descriptor: now withdrawn and closed

### Data and mda
- `peek` returning the current row rather than the row at the cursor: corrected
- A keep mask shorter than its column going unnoticed: now a panic naming the problem
- CSV width, blank lines and quoting handled loosely: now follows RFC 4180, with errors naming the line
- A declared `NUMBER` column turning a bad cell into a null: now a failure
- `trimHeaderNames` and `autoSuffix` ignored: now honoured
- A headerless schema checked against the first data row: now checked against the generated names
- Pair keys colliding in `groupByUnique`: now length-prefixed
- Timestamp offsets out of range accepted: now held to RFC 3339
- `quantile(NaN)` and NaN ordering mishandled: now defined, and skipped by the order statistics
- `TextColumns.adopt` and `gather` trusting their inputs: offsets, UTF-8 and row ranges are now checked

### Json
- Five read paths with five number grammars: one RFC 8259 grammar
- Raw control bytes and lone surrogates accepted: now refused
- Trailing content after a value accepted: now refused
- Non-finite floats written: now refused by the writer
- A mismatched close reported after the frame was popped: now reported first

### Logger and Regex
- Control characters written unescaped: all now escaped
- A nested multiplex's partial success not counted as written: now counted
- The `OFF` level still emitting: now silent
- NaN and infinities written as bare tokens: now quoted strings
- An empty regex group name accepted: now refused

### epm
- Version ranges keeping only the last comparator: now intersected
- An installed remote dependency never found in the cache: install and resolve now share one naming rule
- Linux library detection and link arguments computed in several places: now one source
- A failing build step that printed nothing going unnamed: now named with its exit code
- Failed writes of the lock file, settings and manifests going unreported: now reported, with exit 1
- A dependency's error output printed twice: now printed once
- `clean` reporting success when something could not be removed: now exits 1
- A command-line typo scrolling off the screen under the usage text: now one short diagnostic with a suggestion
- A missing module folder reported as a bare sentence: now a catalogued error that offers the closest name

### Kernel
- Two list iterators relying on an assertion that a production build removes: they now end in an unreachable trap
