// Private allocator test: failures occur before the corresponding real allocation.
#include "../titan-storage.h"
#include "nexus-integration.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static int attempt, fail_at, live, created, released;

void *titan_test_calloc(size_t count, size_t width) {
    if (++attempt == fail_at) return NULL;
    void *block = calloc(count, width);
    CHECK(block);
    ++created;
    ++live;
    return block;
}

void titan_test_free(void *block) {
    CHECK(block && live > 0);
    --live;
    ++released;
    free(block);
}

int main(void) {
    CHECK(!titan_array(SIZE_MAX, 2) && !titan_array(0, 2) && !attempt);
    nexus_context_t *original = nexus_integration_init_for_llama(1, 1, 4);
    CHECK(original && live == 4);
    for (int i = 1; i <= 4; ++i) {
        attempt = 0;
        fail_at = i;
        CHECK(nexus_integration_init_for_llama(1, 1, 4) == NULL);
        CHECK(attempt == i && live == 4);
        nexus_llama_placement_fn fn = NULL;
        void *ctx = NULL;
        CHECK(!nexus_integration_get_llama_callback(&fn, &ctx));
        CHECK(fn && ctx == original && fn(i - 1, 64, ctx) == 0);
    }
    // Count overflow is rejected before the allocator. This large-count probe
    // fails on the descriptor allocation itself, without reserving large memory.
    fail_at = 3;
    attempt = 0;
    CHECK(!nexus_integration_init_for_llama(1, 1, INT32_MAX) && attempt == 3 && live == 4);
    fail_at = 0;
    CHECK(nexus_integration_init_for_llama(1, 1, 4) && live == 4);
    nexus_integration_free();
    nexus_integration_free();
    CHECK(!live && created == released);
    printf("allocator failures=5 created=%d released=%d live=%d PASS\n", created, released, live);
    return 0;
}
