#include "nexus_simple.h"
#include <stdio.h>
#define EXPECT(test) do { if (!(test)) { fprintf(stderr, "failed: %s\n", #test); return 1; } } while (0)
int main(void) {
    nexus_memory_t * m = nexus_memory_create(0, 16, 0, NULL);
    EXPECT(!nexus_memory_ingest(m, "word", 4, "a"));
    EXPECT(!nexus_memory_ingest(m, "word", 4, "b"));
    EXPECT(nexus_memory_ingest(m, "third", 5, "a") < 0);
    nexus_memory_result_t * hits = nexus_memory_query(m, "wordxxxxx", 4, 7, "a");
    EXPECT(hits && hits->count == 1);
    nexus_memory_result_free(hits);
    nexus_memory_free(m);
    nexus_retrieval_t * r = nexus_retrieval_create(2, 2, false);
    float v1[] = {7, 0}, v2[] = {0, 0.05f}, zero[] = {0, 0};
    EXPECT(!nexus_retrieval_add_document(r, 10, "A", 1, v1));
    EXPECT(!nexus_retrieval_add_document(r, 20, "B", 1, v2));
    EXPECT(!nexus_retrieval_search(r, zero, 1));
    nexus_retrieval_result_t * ranked = nexus_retrieval_search(r, v2, 1);
    EXPECT(ranked && ranked->count == 1 && ranked->doc_ids[0] == 20 && ranked->scores[0] == 1);
    nexus_retrieval_result_free(ranked);
    nexus_retrieval_free(r);
    EXPECT(!nexus_generation_create(NULL, "model", 4096, 32));
    EXPECT(!nexus_rewriting_create(NULL, false));
    return 0;
}
