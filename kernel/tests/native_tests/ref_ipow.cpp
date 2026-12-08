// ref_ipow.cpp — the REF side of ipowOracle: today's `ev_ipow<T>` / `ev_factorial<T>`
// (EV_numeric.hpp) behind the C names of EV_numeric_native.h, with the MathError
// they raise on overflow (in its EvRaised carrier) caught into EV_NUM_OVERFLOW.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Links the staged kernel (needs lib,build): MathError's constructor is there.
#include "ENVZN.hpp"

#include <cstdio>
#include <cstdlib>

// A PANIC throws one `ENVZN::EvRaised` carrier owning the raised object (no error
// class has a C++ base; LENS_LOWERING_DESIGN.md Phase 3 step 6), so the catch below
// takes the carrier. It drops the object through `_ev_dispatch_drop`, which an Envzn
// executable defines over its world; this adapter's world is the one class
// `ev_ipow` / `ev_factorial` raise, MathError. It overrides the suite's weak
// trapping stub (ev_dispatch_stub.cpp); any other tag traps here too.
extern "C" void _ev_dispatch_drop(void* self) {
    if (*static_cast<const ::EvType* const*>(self) == &ENVZN::MathError::_ev_type) {
        ENVZN::_ev_drop_exact(static_cast<ENVZN::MathError*>(self));
        return;
    }
    std::fprintf(stderr, "ref_ipow: _ev_dispatch_drop on a class outside this oracle's world\n");
    std::abort();
}

#define EV_REF_NUMERIC(sfx, T)                                                       \
    extern "C" int ev_ipow_##sfx(T b, T e, T* out) {                                 \
        try { *out = ENVZN::ev_ipow<T>(b, e); return 0; }                            \
        catch (ENVZN::EvRaised&) { return 1; }                                      \
    }                                                                                \
    extern "C" int ev_factorial_##sfx(T n, T* out) {                                 \
        try { *out = ENVZN::ev_factorial<T>(n); return 0; }                          \
        catch (ENVZN::EvRaised&) { return 1; }                                      \
    }

EV_REF_NUMERIC(i8, int8_t)
EV_REF_NUMERIC(i16, int16_t)
EV_REF_NUMERIC(i32, int32_t)
EV_REF_NUMERIC(i64, int64_t)
EV_REF_NUMERIC(i128, __int128)
EV_REF_NUMERIC(u8, uint8_t)
EV_REF_NUMERIC(u16, uint16_t)
EV_REF_NUMERIC(u32, uint32_t)
EV_REF_NUMERIC(u64, uint64_t)
EV_REF_NUMERIC(u128, unsigned __int128)
