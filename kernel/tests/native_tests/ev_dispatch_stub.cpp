// ev_dispatch_stub.cpp — the drop dispatcher an oracle has no world to define.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// A drop through a lens (`_ev_drop`, EV_handles.hpp) calls `_ev_dispatch_drop`,
// which an Envzn EXECUTABLE defines over every class in its world
// (LENS_LOWERING_DESIGN.md §6.2, Option A); libENVZN reaches it with
// `-undefined dynamic_lookup`. An oracle is not an Envzn executable, so it has no
// class world to dispatch over and the symbol is undefined at its link. This stub
// is linked into every C++ oracle by native_suite.py and TRAPS: an
// oracle that drops an object through a lens is testing something it cannot see,
// and it must fail loudly rather than leak or free the wrong way. Test-only —
// it never joins the kernel's native glob.

#include <cstdio>
#include <cstdlib>

// WEAK: an oracle that raises errors is the executable of a small world and defines
// the real dispatcher over it (ehParity.cpp, ref_ipow.cpp); its definition wins.
extern "C" __attribute__((weak)) void _ev_dispatch_drop(void* self)
{
    std::fprintf(stderr,
                 "ev_dispatch_stub: _ev_dispatch_drop(%p) reached in an oracle, which has no "
                 "class world to dispatch over\n", self);
    std::abort();
}
