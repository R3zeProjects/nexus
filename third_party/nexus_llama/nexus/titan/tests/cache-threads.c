// Independent owners only. Sharing one mutable cache needs external locking.
#include "nexus-kv-cache.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "cache threads:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void run_exercise(unsigned id) {
    for (unsigned i = 0; i < 128; ++i) {
        enum nexus_kv_quant_format mode = (enum nexus_kv_quant_format)((i + id) % 4);
        nexus_kv_cache_t *c = nexus_kv_cache_create(8, 2, 1, 2, mode);
        CHECK(c);
        float k[32] = {0}, v[32] = {0}, a[32], b[32];
        k[0] = (float)(id + 1);
        k[16] = (float)(i + 1);
        v[0] = -k[16];
        v[16] = -k[0];
        CHECK(!nexus_kv_cache_quantize(c, k, v, 8, 2));
        CHECK(!nexus_kv_cache_dequantize(c, a, b, 1, 2));
        CHECK(a[0] == k[0] && a[2] == k[16] && b[0] == v[0] && b[2] == v[16]);
        nexus_kv_cache_free(c);
    }
}

#ifdef _WIN32
static DWORD WINAPI exercise(LPVOID arg) {
    run_exercise(*(const unsigned *)arg);
    return 0;
}
#else
static void *exercise(void *arg) {
    run_exercise(*(const unsigned *)arg);
    return NULL;
}
#endif

int main(void) {
    unsigned ids[8];
#ifdef _WIN32
    HANDLE workers[8];
    for (unsigned j = 0; j < 8; ++j) {
        ids[j] = j;
        workers[j] = CreateThread(NULL, 0, exercise, ids + j, 0, NULL);
        CHECK(workers[j] != NULL);
    }
    for (unsigned j = 0; j < 8; ++j) {
        CHECK(WaitForSingleObject(workers[j], INFINITE) == WAIT_OBJECT_0);
        CHECK(CloseHandle(workers[j]));
    }
#else
    pthread_t workers[8];
    for (unsigned j = 0; j < 8; ++j) {
        ids[j] = j;
        CHECK(!pthread_create(workers + j, NULL, exercise, ids + j));
    }
    for (unsigned j = 0; j < 8; ++j) CHECK(!pthread_join(workers[j], NULL));
#endif
    puts("cache workers=8 independent objects=1024 formats=4 PASS");
    return 0;
}
