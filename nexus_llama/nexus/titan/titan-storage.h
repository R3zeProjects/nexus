#ifndef NEXUS_TITAN_C_MEMORY_H
#define NEXUS_TITAN_C_MEMORY_H

#include <stdint.h>
#include <stdlib.h>

// Only the private fault-injection target supplies these functions. The ordinary
// static library exposes no allocator hooks or extra C ABI symbols.
#ifdef NEXUS_TITAN_ALLOC_TEST
void *titan_test_calloc(size_t count, size_t width);
void titan_test_free(void *block);
#endif

static inline void *titan_array(size_t count, size_t width) {
    if (!count || !width || count > SIZE_MAX / width) return NULL;
#ifdef NEXUS_TITAN_ALLOC_TEST
    return titan_test_calloc(count, width);
#else
    return calloc(count, width);
#endif
}

static inline void titan_release(void *block) {
    if (!block) return;
#ifdef NEXUS_TITAN_ALLOC_TEST
    titan_test_free(block);
#else
    free(block);
#endif
}

static inline float titan_gib(uint64_t bytes) {
    return (float)((double)bytes * 0x1p-30);
}

#endif
