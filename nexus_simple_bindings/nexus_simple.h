#ifndef NEXUS_SIMPLE_H
#define NEXUS_SIMPLE_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Nexus Simple - C/C++ Core Library
// Lightweight local-LLM-first memory, retrieval, and generation
// ============================================================================

// Memory backend
typedef struct nexus_memory nexus_memory_t;

// Retrieval index
typedef struct nexus_retrieval nexus_retrieval_t;

// Generation context
typedef struct nexus_generation nexus_generation_t;

// Rewriting engine
typedef struct nexus_rewriting nexus_rewriting_t;

// Main engine combining all components
typedef struct {
    nexus_memory_t* memory;
    nexus_retrieval_t* retrieval;
    nexus_generation_t* generation;
    nexus_rewriting_t* rewriting;
} nexus_engine_t;

// ============================================================================
// Memory API
// ============================================================================

// In-memory exact-substring store. RAM budget applies to UTF-8 payloads and namespaces.
// GPU, disk and storage path are reserved; use Python NexusMemory for persistence.
nexus_memory_t* nexus_memory_create(
    uint64_t vram_budget_bytes,
    uint64_t ram_budget_bytes,
    uint64_t nvme_budget_bytes,
    const char* storage_path
);

// Ingest text into memory
int nexus_memory_ingest(
    nexus_memory_t* mem,
    const char* text,
    uint32_t text_len,
    const char* namespace_id
);

// Query memory
typedef struct {
    char** results;
    uint32_t* relevance_scores;
    int count;
} nexus_memory_result_t;

nexus_memory_result_t* nexus_memory_query(
    nexus_memory_t* mem,
    const char* query,
    uint32_t query_len,
    int top_k,
    const char* namespace_id
);

void nexus_memory_result_free(nexus_memory_result_t* result);
void nexus_memory_free(nexus_memory_t* mem);

// ============================================================================
// Retrieval API (normalized cosine; enable_bm25 reserved for text queries)
// ============================================================================

// Create retrieval index
nexus_retrieval_t* nexus_retrieval_create(
    uint32_t embedding_dim,
    uint32_t max_docs,
    bool enable_bm25
);

// Add document to index
int nexus_retrieval_add_document(
    nexus_retrieval_t* ret,
    uint32_t doc_id,
    const char* text,
    uint32_t text_len,
    const float* embeddings  // embedding_dim floats
);

// Search documents
typedef struct {
    uint32_t* doc_ids;
    float* scores;
    int count;
} nexus_retrieval_result_t;

nexus_retrieval_result_t* nexus_retrieval_search(
    nexus_retrieval_t* ret,
    const float* query_embedding,
    int top_k
);

void nexus_retrieval_result_free(nexus_retrieval_result_t* result);
void nexus_retrieval_free(nexus_retrieval_t* ret);

// ============================================================================
// Generation API (LocalLLM Client)
// ============================================================================

// Create generation context
nexus_generation_t* nexus_generation_create(
    const char* endpoint_url,  // e.g., "http://127.0.0.1:8080/v1/chat/completions"
    const char* model_name,
    uint32_t ctx_tokens,
    uint32_t max_tokens
);

// Generate text
typedef struct {
    char* text;
    uint32_t tokens_in;
    uint32_t tokens_out;
    float elapsed_ms;
} nexus_generation_result_t;

nexus_generation_result_t* nexus_generate(
    nexus_generation_t* gen,
    const char* prompt,
    uint32_t prompt_len,
    float temperature
);

void nexus_generation_result_free(nexus_generation_result_t* result);
void nexus_generation_free(nexus_generation_t* gen);

// ============================================================================
// Rewriting Engine API
// ============================================================================

// Rewriting styles
enum nexus_rewrite_style {
    NEXUS_REWRITE_FORMAL = 0,
    NEXUS_REWRITE_CASUAL = 1,
    NEXUS_REWRITE_TECHNICAL = 2,
    NEXUS_REWRITE_CREATIVE = 3,
    NEXUS_REWRITE_SIMPLIFIED = 4,
    NEXUS_REWRITE_CONCISE = 5,
};

// Create rewriting engine
nexus_rewriting_t* nexus_rewriting_create(
    nexus_generation_t* gen,
    bool enable_caching
);

// Rewrite text
typedef struct {
    char* original_text;
    char* rewritten_text;
    uint32_t tokens_in;
    uint32_t tokens_out;
    float elapsed_ms;
    float quality_score; // NaN: unmeasured. Cache hits have zero tokens and elapsed_ms.
} nexus_rewrite_result_t;

nexus_rewrite_result_t* nexus_rewrite(
    nexus_rewriting_t* rw,
    const char* text,
    uint32_t text_len,
    enum nexus_rewrite_style style
);

void nexus_rewrite_result_free(nexus_rewrite_result_t* result);
void nexus_rewriting_free(nexus_rewriting_t* rw);

// ============================================================================
// Main Engine API
// ============================================================================

// Create full engine
nexus_engine_t* nexus_engine_create(
    const char* llm_endpoint,
    const char* storage_path,
    uint64_t vram_budget,
    uint64_t ram_budget,
    uint64_t nvme_budget
);

// Get individual components
nexus_memory_t* nexus_engine_get_memory(nexus_engine_t* engine);
nexus_retrieval_t* nexus_engine_get_retrieval(nexus_engine_t* engine);
nexus_generation_t* nexus_engine_get_generation(nexus_engine_t* engine);
nexus_rewriting_t* nexus_engine_get_rewriting(nexus_engine_t* engine);

// Cleanup
void nexus_engine_free(nexus_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_SIMPLE_H
