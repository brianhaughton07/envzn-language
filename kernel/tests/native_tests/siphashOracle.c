/* siphashOracle.c — the C oracle for the process-global SipHash key (EV_siphash_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * There is no SipHash FUNCTION in this unit — only the process key the hashers
 * share (two uint64 halves, seeded once from ev_random_u64 under pthread_once).
 * So no SipHash test vectors apply here; what this pins is the key's contract:
 * stable for the life of the process, two different halves, one agreed pair when
 * eight threads race the first touch, and a fresh pair in a process forked before
 * the first touch (a key per process, not a key per binary). The first-touch race
 * and the fork case each run in a child forked before any key call in that
 * process, since the parent's own first call would otherwise already have seeded it.
 */
#include "ev_oracle.h"
#include "EV_siphash_native.hpp"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define RACERS 8

static atomic_int gate_ready;
static atomic_int gate_go;
static uint64_t seen[RACERS][2];

static void *racer(void *arg)
{
    int id = (int)(intptr_t)arg;
    atomic_fetch_add(&gate_ready, 1);
    while (!atomic_load(&gate_go)) {
    }
    seen[id][0] = ev_siphash_key0();
    seen[id][1] = ev_siphash_key1();
    return NULL;
}

/* Child body: eight threads touch the key for the first time together. Writes
   {all-agree flag, key0, key1} to `fd`. */
static void race_child(int fd)
{
    pthread_t t[RACERS];
    for (int i = 0; i < RACERS; i++) {
        pthread_create(&t[i], NULL, racer, (void *)(intptr_t)i);
    }
    while (atomic_load(&gate_ready) < RACERS) {
    }
    atomic_store(&gate_go, 1);
    for (int i = 0; i < RACERS; i++) {
        pthread_join(t[i], NULL);
    }
    uint64_t msg[3];
    msg[0] = 1;
    for (int i = 1; i < RACERS; i++) {
        if (seen[i][0] != seen[0][0] || seen[i][1] != seen[0][1]) {
            msg[0] = 0;
        }
    }
    msg[1] = seen[0][0];
    msg[2] = seen[0][1];
    (void)!write(fd, msg, sizeof msg);
}

/* Child body: the plain first touch, reported as {key0, key1}. */
static void pair_child(int fd)
{
    uint64_t msg[2] = {ev_siphash_key0(), ev_siphash_key1()};
    (void)!write(fd, msg, sizeof msg);
}

/* Fork a child running `body`, read `n` bytes of its report into `buf`.
   Returns 1 when the child reported in full and exited 0. */
static int in_child(void (*body)(int), void *buf, size_t n)
{
    int p[2];
    if (pipe(p) != 0) {
        return 0;
    }
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) {
        return 0;
    }
    if (pid == 0) {
        close(p[0]);
        body(p[1]);
        close(p[1]);
        _exit(0);
    }
    close(p[1]);
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(p[0], (char *)buf + got, n - got);
        if (r <= 0) {
            break;
        }
        got += (size_t)r;
    }
    close(p[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return got == n && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(void)
{
    /* Both children are forked before this process's first key call. */
    uint64_t race[3] = {0, 0, 0};
    EV_CHECK(in_child(race_child, race, sizeof race), "the first-touch race child reported");
    EV_CHECK(race[0] == 1, "all %d racing threads saw the same key pair", RACERS);
    EV_CHECK(race[1] != race[2], "the raced pair has two different halves");

    uint64_t child[2] = {0, 0};
    EV_CHECK(in_child(pair_child, child, sizeof child), "the forked child reported its pair");

    uint64_t k0 = ev_siphash_key0();
    uint64_t k1 = ev_siphash_key1();
    EV_CHECK(k0 != k1, "key0 != key1 (%llx)", (unsigned long long)k0);

    int stable = 1;
    for (int i = 0; i < 1000; i++) {
        if (ev_siphash_key0() != k0 || ev_siphash_key1() != k1) {
            stable = 0;
        }
    }
    EV_CHECK(stable, "key0 and key1 are each stable across 1000 calls");

    EV_CHECK(child[0] != k0 || child[1] != k1,
             "a child forked before the first key call seeds its own pair");
    EV_CHECK(child[0] != k0 && child[1] != k1,
             "both halves of the child's pair differ from the parent's");

    return ev_oracle_finish("siphashOracle");
}
