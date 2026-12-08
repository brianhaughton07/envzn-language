/* ehParity.cpp — the C++ SIDE of the duplicated-check parity test (§5.8, S5).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * TEST-ONLY C++. Includes the whole kernel header and links `libENVZN`, because
 * the thing under comparison IS the C++ template: `_ev_checkadd<int32_t>` and
 * its siblings, with the messages they throw.
 *
 * WHY THIS FILE HAS TO EXIST. Step 2b adds a C twin for every compiler-injected
 * check while the C++ template stays exactly where it is (N4: the two systems
 * coexist until the emitter retires). One check in two languages is one fact in
 * two places, and the failure mode is the worst kind — a C build that panics on
 * a case the C++ build accepts, or the reverse, in code nobody changed. Rule S5
 * is that the two must agree; this file is the half that can ask the C++ one.
 *
 * WHAT IT REPORTS, and why it is shaped this way. Each entry point runs ONE case
 * and answers three things: did it raise, what did it say, and what did it
 * return when it did not raise. That is exactly what `ehDriver` asks of the C
 * side through a landing pad, so the two answers are comparable field by field
 * — the message included, because "both raised" is not agreement when one says
 * "division by zero" and the other says "modulo by zero".
 *
 * It does NOT include `EV_personality.h`: that header is C-only by rule S4, and
 * a parity test that broke the separation it exists to protect would be its own
 * counter-example.
 */
#include "ENVZN.hpp"

#include <cstdint>
#include <cstring>
#include <string>

namespace {

/* The C++ throw carries an Envzn `Error`, whose `msg` field is a `char32[]`. The C
 * side carries a plain C string. Comparing them means bringing one to the
 * other, and narrowing the char32 is the lossless direction here: every message
 * in `EV_numeric.hpp` is ASCII. */
std::string narrow(const ENVZN::Error &e)
{
    std::string out;
    // The field (`message` is now the accessor, Error.ev). A NativeArray's methods
    // are free functions since lens-lowering Phase 3, so the cells are read off
    // its C store, as the emitted code reads them.
    const auto &m = e.msg.store;
    const char32_t *cells = static_cast<const char32_t *>(m.data);
    for (int64_t i = 0; i < m.length; ++i) {
        out.push_back(static_cast<char>(static_cast<uint32_t>(cells[i])));
    }
    return out;
}

} // namespace

extern "C" {

/* A PANIC throws one `ENVZN::EvRaised` carrier owning the raised object; no error
 * class has a C++ base, so the catch above takes the carrier and reads the message
 * through the `Error` lens — a parent is a lens on the object's own address, its
 * fields first (LENS_LOWERING_DESIGN.md §2.4, Phase 3 step 6). The carrier drops
 * the object through `_ev_dispatch_drop`, which an Envzn executable defines over
 * its world. This oracle is that executable, and its world is the one class the
 * checked-arithmetic helpers raise (`_ev_math_throw`, EV_helpers.hpp): MathError.
 * Any other tag is a raise this oracle does not expect, and traps. */
void _ev_dispatch_drop(void *self)
{
    if (*static_cast<const ::EvType *const *>(self) == &ENVZN::MathError::_ev_type) {
        ENVZN::_ev_drop_exact(static_cast<ENVZN::MathError *>(self));
        return;
    }
    std::fprintf(stderr, "ehParity: _ev_dispatch_drop on a class outside this oracle's world\n");
    std::abort();
}

/* Filled by whichever entry point ran last. `ehDriver` reads them straight
 * after the call; nothing here is re-entrant, and nothing needs to be. */
int ev_parity_raised = 0;
char ev_parity_message[256];
long long ev_parity_value = 0;

#define EV_PARITY_RUN(EXPR)                                                                        \
    do {                                                                                           \
        ev_parity_raised = 0;                                                                      \
        ev_parity_message[0] = '\0';                                                               \
        ev_parity_value = 0;                                                                       \
        try {                                                                                      \
            ev_parity_value = static_cast<long long>(EXPR);                                        \
        } catch (ENVZN::EvRaised &r) {                                                             \
            ev_parity_raised = 1;                                                                  \
            std::string m = narrow(*static_cast<const ENVZN::Error *>(r.obj));                     \
            std::snprintf(ev_parity_message, sizeof ev_parity_message, "%s", m.c_str());           \
        }                                                                                          \
    } while (0)

/* One entry point per (operation, width). The dispatch is on the C side, which
 * keeps this file free of tables: it answers a question, it does not decide
 * which question to ask. */
#define EV_PARITY_ARITH(SUFFIX, TYPE)                                                              \
    void ev_parity_add_##SUFFIX(long long a, long long b)                                          \
    {                                                                                              \
        EV_PARITY_RUN(ENVZN::_ev_checkadd<TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b)));      \
    }                                                                                              \
    void ev_parity_sub_##SUFFIX(long long a, long long b)                                          \
    {                                                                                              \
        EV_PARITY_RUN(ENVZN::_ev_checksub<TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b)));      \
    }                                                                                              \
    void ev_parity_mul_##SUFFIX(long long a, long long b)                                          \
    {                                                                                              \
        EV_PARITY_RUN(ENVZN::_ev_checkmul<TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b)));      \
    }                                                                                              \
    void ev_parity_div_##SUFFIX(long long a, long long b)                                          \
    {                                                                                              \
        EV_PARITY_RUN(                                                                             \
            (ENVZN::_ev_checkdiv<TYPE, TYPE, TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b))));  \
    }                                                                                              \
    void ev_parity_mod_##SUFFIX(long long a, long long b)                                          \
    {                                                                                              \
        EV_PARITY_RUN(                                                                             \
            (ENVZN::_ev_checkmod<TYPE, TYPE, TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b))));  \
    }                                                                                              \
    void ev_parity_floordiv_##SUFFIX(long long a, long long b)                                     \
    {                                                                                              \
        EV_PARITY_RUN(                                                                             \
            (ENVZN::_ev_floordiv<TYPE, TYPE, TYPE>(static_cast<TYPE>(a), static_cast<TYPE>(b))));  \
    }                                                                                              \
    void ev_parity_shl_##SUFFIX(long long v, long long n)                                          \
    {                                                                                              \
        EV_PARITY_RUN(ENVZN::_ev_shl(static_cast<TYPE>(v), n));                                    \
    }                                                                                              \
    void ev_parity_shr_##SUFFIX(long long v, long long n)                                          \
    {                                                                                              \
        EV_PARITY_RUN(ENVZN::_ev_shr(static_cast<TYPE>(v), n));                                    \
    }

EV_PARITY_ARITH(i8, int8_t)
EV_PARITY_ARITH(i16, int16_t)
EV_PARITY_ARITH(i32, int32_t)
EV_PARITY_ARITH(i64, int64_t)
EV_PARITY_ARITH(u8, uint8_t)
EV_PARITY_ARITH(u16, uint16_t)
EV_PARITY_ARITH(u32, uint32_t)
EV_PARITY_ARITH(u64, uint64_t)

#undef EV_PARITY_ARITH
#undef EV_PARITY_RUN

} // extern "C"
