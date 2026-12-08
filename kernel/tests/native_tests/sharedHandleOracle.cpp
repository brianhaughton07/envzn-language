// sharedHandleOracle.cpp — the intrusive `_ev_shared<T>` handle, checked.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Pins the layout of docs/specifications-drafted/shared-arc-design.md: one
// word, the strong count at `obj − 8`, the allocation starting and freed at
// `obj − 8`. Run under ASan + UBSan (run.sh): a wrong free address, a
// double free, a leak or a use-after-free is invisible to an assertion and
// fatal to the sanitizer.
//
// Build/run:  clang++ -std=c++20 -fsanitize=address,undefined -I../../native \
//                 sharedHandleOracle.cpp -o sharedHandleOracle && ./sharedHandleOracle
#include "ENVZN.hpp"
#include <cstdio>
#include <cstdlib>

using ENVZN::_ev_shared;
using ENVZN::make_ev_shared;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", \
                        __FILE__, __LINE__, #c); ++failures; } } while (0)

static int live = 0;             // objects constructed and not yet destroyed

struct Mon {                     // stands in for a SHARED CLASS monitor
    virtual ~Mon() { --live; }
    int64_t v;
    explicit Mon(int64_t x) : v(x) { ++live; }
};
struct Chan : Mon {              // a derived monitor, for the upcast path
    int32_t extra = 7;
    explicit Chan(int64_t x) : Mon(x) {}
};
struct Holder {                  // a SHARED MUTABLE REFERENCE field's holder
    _ev_shared<Mon> ref;
    explicit Holder(Mon* borrowed) : ref(_ev_shared<Mon>::share(borrowed)) {}
};

static uint64_t count_at(const void* obj) {
    return reinterpret_cast<const std::atomic<uint64_t>*>(
        static_cast<const char*>(obj) - 8)->load();
}

int main() {
    // One word.
    CHECK(sizeof(_ev_shared<Mon>) == sizeof(void*));

    // Owner only: count 1 at obj − 8, destroyed and freed on drop.
    {
        auto o = make_ev_shared<Mon>(1);
        CHECK(live == 1);
        CHECK(o.use_count() == 1);
        CHECK(count_at(o.get()) == 1);
        CHECK(reinterpret_cast<uintptr_t>(o.get()) % 8 == 0);
    }
    CHECK(live == 0);

    // Owner + two holders, every drop order: the object lives until the last.
    for (int order = 0; order < 3; ++order) {
        auto* o = new _ev_shared<Mon>(make_ev_shared<Mon>(2));
        auto* a = new Holder(o->get());
        auto* b = new Holder(o->get());
        CHECK(o->use_count() == 3);
        if (order == 0) { delete o; CHECK(live == 1); delete a; CHECK(live == 1); delete b; }
        if (order == 1) { delete a; delete o; CHECK(live == 1); CHECK(b->ref->v == 2); delete b; }
        if (order == 2) { delete b; delete a; CHECK(live == 1); delete o; }
        CHECK(live == 0);
    }

    // Copy, move, assignment.
    {
        auto o = make_ev_shared<Mon>(3);
        _ev_shared<Mon> c = o;                 // copy: +1
        CHECK(o.use_count() == 2);
        _ev_shared<Mon> m = std::move(c);      // move: unchanged
        CHECK(o.use_count() == 2 && !c.is_valid());
        m = o;                                 // same object: stays 2
        CHECK(o.use_count() == 2);
        m = nullptr;
        CHECK(o.use_count() == 1);
    }
    CHECK(live == 0);

    // Upcast: a base handle still reaches the count at the MOST-DERIVED start,
    // and the last release destroys the whole derived object.
    {
        auto d = make_ev_shared<Chan>(4);
        _ev_shared<Mon> up = d;
        CHECK(d.use_count() == 2 && up.use_count() == 2);
        auto h = _ev_shared<Mon>::share(up.get());
        CHECK(d.use_count() == 3);
        d = nullptr;
        CHECK(live == 1 && up->v == 4);
    }
    CHECK(live == 0);

    // release() / adopt round trip — the class-return protocol.
    {
        auto o = make_ev_shared<Mon>(5);
        Mon* raw = o.release();
        CHECK(!o.is_valid() && count_at(raw) == 1);
        _ev_shared<Mon> back(raw);
        CHECK(back.use_count() == 1 && live == 1);
    }
    CHECK(live == 0);

    if (failures) {
        std::fprintf(stderr, "sharedHandleOracle: %d FAILED\n", failures);
        return 1;
    }
    std::printf("sharedHandleOracle: PASS\n");
    return 0;
}
