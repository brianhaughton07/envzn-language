/* timerOracle.c — the C oracle for the monotonic nanosecond clock (EV_timer_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ev_monotonic_nanos backs MeasuringTimer: CLOCK_UPTIME_RAW on Apple, CLOCK_MONOTONIC
 * elsewhere, as int64 nanoseconds. What a timer needs from it, and what this pins:
 * it is positive; it never goes backwards, in one thread or in each of several
 * running at once; and its unit is the nanosecond — a 10 ms sleep advances it by
 * at least 10,000,000 and by well under two seconds (a microsecond or tick unit
 * fails the floor, a wrong scale the ceiling). Timing-sensitive, so the row is serial.
 */
#include "ev_oracle.h"
#include "EV_timer_native.hpp"

#include <pthread.h>
#include <stdint.h>
#include <time.h>

#define THREADS 4
#define THREAD_READS 200000

static void *reader(void *arg)
{
    long *backwards = (long *)arg;
    int64_t prev = ev_monotonic_nanos();
    for (int i = 0; i < THREAD_READS; i++) {
        int64_t now = ev_monotonic_nanos();
        if (now < prev) {
            (*backwards)++;
        }
        prev = now;
    }
    return NULL;
}

int main(void)
{
    int64_t first = ev_monotonic_nanos();
    EV_CHECK(first > 0, "the clock reads positive (%lld)", (long long)first);

    long backwards = 0;
    int64_t prev = first;
    for (int i = 0; i < 1000000; i++) {
        int64_t now = ev_monotonic_nanos();
        if (now < prev) {
            backwards++;
        }
        prev = now;
    }
    EV_CHECK(backwards == 0, "%ld of 1,000,000 consecutive reads went backwards", backwards);

    pthread_t t[THREADS];
    long per[THREADS] = {0};
    for (int i = 0; i < THREADS; i++) {
        pthread_create(&t[i], NULL, reader, &per[i]);
    }
    for (int i = 0; i < THREADS; i++) {
        pthread_join(t[i], NULL);
    }
    for (int i = 0; i < THREADS; i++) {
        EV_CHECK(per[i] == 0, "thread %d saw %ld backward steps in %d reads", i, per[i], THREAD_READS);
    }

    struct timespec req = {0, 10000000L};
    int64_t before = ev_monotonic_nanos();
    while (nanosleep(&req, &req) != 0) {
    }
    int64_t delta = ev_monotonic_nanos() - before;
    EV_CHECK(delta >= 10000000LL, "a 10 ms sleep advanced the clock by only %lld ns", (long long)delta);
    EV_CHECK(delta < 2000000000LL, "a 10 ms sleep advanced the clock by %lld ns (>= 2 s)", (long long)delta);

    return ev_oracle_finish("timerOracle");
}
