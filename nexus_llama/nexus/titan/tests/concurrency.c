#define _POSIX_C_SOURCE 200809L
#include "nexus-integration.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "threads:%d: %s\n", __LINE__, #x); abort(); } } while (0)
enum { WORKERS = 8, CYCLES = 128 };
static pthread_barrier_t meeting;
static nexus_context_t *owners[WORKERS];

static void sync_all(void) {
    int result = pthread_barrier_wait(&meeting);
    CHECK(!result || result == PTHREAD_BARRIER_SERIAL_THREAD);
}

static void *load(void *arg) {
    const int me = *(int *)arg;
    for (int step = 0; step < CYCLES; ++step) {
        const int ram = (step + me) & 1;
        owners[me] = nexus_integration_init_for_llama(ram ? 0 : 1, 1, 2);
        CHECK(owners[me]);
        sync_all();
        for (int i = 0; i < WORKERS; ++i) {
            if (i != me) CHECK(owners[i] != owners[me]);
        }
        nexus_llama_placement_fn fn = NULL;
        void *owner = NULL;
        CHECK(!nexus_integration_get_llama_callback(&fn, &owner));
        CHECK(owner == owners[me] && fn && fn(0, 4096, owner) == ram);
        CHECK(!nexus_integration_init_for_llama(1, 1, 0));
        CHECK(!nexus_integration_get_llama_callback(&fn, &owner) && owner == owners[me]);
        CHECK(fn(1, 2048, owner) == ram);
        sync_all();
        nexus_integration_free();
        CHECK(nexus_integration_get_llama_callback(&fn, &owner) == -1 && !owner && !fn);
    }
    return NULL;
}

int main(void) {
    pthread_t workers[WORKERS];
    int ids[WORKERS];
    CHECK(!pthread_barrier_init(&meeting, NULL, WORKERS));
    for (int i = 0; i < WORKERS; ++i) {
        ids[i] = i;
        CHECK(!pthread_create(&workers[i], NULL, load, &ids[i]));
    }
    for (int i = 0; i < WORKERS; ++i) CHECK(!pthread_join(workers[i], NULL));
    CHECK(!pthread_barrier_destroy(&meeting));
    printf("thread-local contexts=%d calls=%d PASS\n", WORKERS * CYCLES, WORKERS * CYCLES * 2);
    return 0;
}
