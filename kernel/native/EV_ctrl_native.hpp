// EV_ctrl_native.hpp — the control-block ABI behind Envzn's heap object
// model.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// WHY THESE EXIST. Every heap-allocated `T` in Envzn is paired with a
// separately allocated 12-byte control block, so a `REFERENCE T` can read
// `alive` after the object's bytes are gone. That protocol belongs to the
// kernel, not to the code that uses it: the handle types in EV_handles.hpp
// implement it once, and these four functions are the same protocol as plain C
// symbols, for emitted code that calls it by name.
//
// The protocol is ordering-sensitive, not merely structural: `publish` must
// follow the object's INIT, `expire` must precede its CLEANUP, and both are
// release-stores that pair with the acquire in `_ev_weak::lock()`. A caller
// that inlined the protocol would be one edit away from a silent data race
// that compiles cleanly.
//
// They are real symbols in libENVZN, which is why the bodies live in a .c file
// and not here.
//
// Position: global scope, not inside `namespace ENVZN { ... }`. ENVZN.hpp
// includes this outside the namespace, alongside the other `*_native.hpp`
// headers, so these have C linkage.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#pragma once

// Read two ways: by EV_ctrl_native.c as C11 and by ENVZN.hpp as C++. The
// includes are ones that parse in both, and the `extern "C"` block is wrapped
// in `__cplusplus` so the C compilation never sees it.
#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#include <stdbool.h>
#endif

    // Allocate a control block and initialise its three fields.
    //
    //   heap CREATE              -> ev_ctrl_new(false, 1, 0)
    //   a shared handle          -> ev_ctrl_new(false, 1, 1)
    //   adopting a built object  -> ev_ctrl_new(true,  1, 0/1)
    //
    // `weak_count` starts at 1 because the owning handle holds a slot; it is
    // not an observer count. `alive` is a parameter and not forced false:
    // adopting wraps an already-built `T`, where alive-at-birth is correct.
    //
    // The 12-byte size stays inside this function. No caller learns it, which
    // keeps a switch to a fixed-size pool a kernel-internal decision.
    //
    // Does:    allocates and initialises a 12-byte control block.
    // When:    creating a heap object (CREATE), a shared handle, or adopting a built object.
    // Expects: alive: true only when adopting. weak_count: 1. strong_count: 0, or 1 if shared.
    // Returns: the block; never NULL.
    // Frees:   nothing. ev_ctrl_drop frees it when the last weak slot goes.
    // Fails:   never returns NULL.
    // Panics:  out of memory only.
    void* ev_ctrl_new(bool alive, uint32_t weak_count, uint32_t strong_count);

    // Release-store `alive = true`. Call after the object's INIT returns and
    // not one instruction earlier: this release is what makes the constructed
    // object visible to an acquiring observer.
    //
    // Does:    release-stores alive = true.
    // When:    right after the object's INIT returns, never earlier.
    // Expects: ctrl: the object's control block.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    void ev_ctrl_publish(void* ctrl);

    // Release-store `alive = false`. Call on the drop path before the object's
    // CLEANUP runs and before its bytes are freed, so a concurrent observer
    // sees expiry before T's storage is touched.
    //
    // Not merged with ev_ctrl_publish, though both are a release-store to the
    // same field: their ordering obligations are opposite (publish follows
    // INIT, expire precedes CLEANUP), and a bool parameter would put two
    // different contracts behind one signature and lose both at the call site.
    //
    // Does:    release-stores alive = false.
    // When:    on the drop path, before the object's CLEANUP and before its free.
    // Expects: ctrl: the object's control block.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    void ev_ctrl_expire(void* ctrl);

    // Release this owner's weak slot; free the block if it was the last.
    // Call after the object's bytes are freed. It cannot merge with expire: the
    // object's CLEANUP and its free run in between, and only the caller can
    // run those.
    //
    // Does:    releases this owner's weak slot; frees the block when it was the last.
    // When:    after the object's bytes are freed.
    // Expects: ctrl: the object's control block.
    // Returns: nothing.
    // Frees:   the control block, when the last slot goes.
    // Fails:   never.
    // Panics:  never.
    void ev_ctrl_drop(void* ctrl);

#ifdef __cplusplus
}
#endif
