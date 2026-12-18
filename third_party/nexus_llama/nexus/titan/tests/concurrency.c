#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "nexus-integration.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "threads:%d: %s\n", __LINE__, #x); abort(); } } while (0)
enum { WORKERS = 8, CYCLES = 128 };
#ifdef _WIN32
static SYNCHRONIZATION_BARRIER meeting;
#else
static pthread_barrier_t meeting;
#endif
static nexus_context_t *owners[WORKERS];

static void sync_all(void) {
#ifdef _WIN32
    (void)EnterSynchronizationBarrier(&meeting, 0);
#else
    int result = pthread_barrier_wait(&meeting);
    CHECK(!result || result == PTHREAD_BARRIER_SERIAL_THREAD);
#endif
}

static void run_worker(int me) {
    for (int step = 0; step < CYCLES; ++step) {
        const int ram = (step + me) & 1;
        owners[me] = nexus_integration_init_for_llama(ram ? 0.0f : 1.0f, 1.0f, 2);
        CHECK(owners[me]);
        sync_all();
        for (int i = 0; i < WORKERS; ++i) {
            if (i != me) CHECK(owners[i] != owners[me]);
        }
        nexus_llama_placement_fn fn = NULL;
        void *owner = NULL;
        CHECK(!nexus_integration_get_llama_callback(&fn, &owner));
        CHECK(owner == owners[me] && fn && fn(0, 4096, owner) == ram);
        CHECK(!nexus_integration_init_for_llama(1.0f, 1.0f, 0));
        CHECK(!nexus_integration_get_llama_callback(&fn, &owner) && owner == owners[me]);
        CHECK(fn(1, 2048, owner) == ram);
        sync_all();
        nexus_integration_free();
        CHECK(nexus_integration_get_llama_callback(&fn, &owner) == -1 && !owner && !fn);
    }
}

#ifdef _WIN32
static DWORD WINAPI load(LPVOID arg) {
    run_worker(*(int *)arg);
    return 0;
}
#else
static void *load(void *arg) {
    run_worker(*(int *)arg);
    return NULL;
}
#endif

int main(void) {
    int ids[WORKERS];
#ifdef _WIN32
    HANDLE workers[WORKERS];
    CHECK(InitializeSynchronizationBarrier(&meeting, WORKERS, -1));
    for (int i = 0; i < WORKERS; ++i) {
        ids[i] = i;
        workers[i] = CreateThread(NULL, 0, load, &ids[i], 0, NULL);
        CHECK(workers[i] != NULL);
    }
    for (int i = 0; i < WORKERS; ++i) {
        CHECK(WaitForSingleObject(workers[i], INFINITE) == WAIT_OBJECT_0);
        CHECK(CloseHandle(workers[i]));
    }
    DeleteSynchronizationBarrier(&meeting);
#else
    pthread_t workers[WORKERS];
    CHECK(!pthread_barrier_init(&meeting, NULL, WORKERS));
    for (int i = 0; i < WORKERS; ++i) {
        ids[i] = i;
        CHECK(!pthread_create(&workers[i], NULL, load, &ids[i]));
    }
    for (int i = 0; i < WORKERS; ++i) CHECK(!pthread_join(workers[i], NULL));
    CHECK(!pthread_barrier_destroy(&meeting));
#endif
    printf("thread-local contexts=%d calls=%d PASS\n", WORKERS * CYCLES, WORKERS * CYCLES * 2);
    return 0;
}
