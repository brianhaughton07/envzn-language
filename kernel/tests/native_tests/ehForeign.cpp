/* ehForeign.cpp — the two directions in which an exception can cross between
 * the C++ EH system and the Envzn one.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * TEST-ONLY C++, and the only C++ in this oracle. `growthOracle.cpp` is the
 * precedent. It is here because the crossing behaviour of §5.8 cannot be
 * observed from one language: it takes a real C++ `throw` and a real C++
 * `catch (...)`, compiled by clang with `__gxx_personality_v0`, on the other
 * side of an Envzn frame.
 *
 * WHAT THE TWO DIRECTIONS MEAN (try-panic-recover-design.md §5.8):
 *
 *   E8  C++ raises, our frame is in the middle. Our personality must run that
 *       frame's cleanups and NEVER match a clause against it. A pass here is
 *       what makes "the two systems coexist" true rather than hopeful.
 *
 *   E9  We raise, a C++ frame is in the middle. A C++ catch-all DOES catch a
 *       foreign exception — that is the Itanium ABI, not a defect — and a C++
 *       destructor DOES run. Six such catch-alls exist in the kernel and the
 *       emitted C++ today, so the hazard is pinned here rather than discovered
 *       later in a mixed image.
 */
#include <exception>

extern "C" {

/* A C++ exception with nothing Envzn about it. */
struct ForeignError {
    int code;
};

void ev_test_cxx_throw(void) { throw ForeignError{42}; }

/* E8 — call `fn` inside a C++ catch-all. Returns 1 if C++ caught it.
 *
 * `fn` is `ev_test_cxx_throw` routed through `ev_probe_cleanup_and_catch`, so
 * the frames between the throw and this catch are: C++ thrower, Envzn frame
 * with a cleanup + catch pad, then here. */
void ev_probe_cleanup_and_catch(void (*fn)(void));

int ev_test_cxx_catches_all(void (*fn)(void))
{
    try {
        ev_probe_cleanup_and_catch(fn);
    } catch (...) {
        return 1;
    }
    return 0;
}

/* E9 — a C++ frame with a destructor, wrapping a call that raises an Envzn
 * exception. Returns 1 if the C++ catch-all caught it; `*dtor_ran` records
 * whether the destructor ran on the way out. */
namespace {
struct DtorWitness {
    int *flag;
    explicit DtorWitness(int *f) : flag(f) {}
    ~DtorWitness() { *flag = 1; }
};
} // namespace

int ev_test_cxx_frame_with_dtor(void (*fn)(void), int *dtor_ran)
{
    try {
        DtorWitness w(dtor_ran);
        fn();
    } catch (...) {
        return 1;
    }
    return 0;
}

} // extern "C"
