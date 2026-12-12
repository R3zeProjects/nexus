#include "nexus_simple.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

// strdup for Windows compatibility
static char* nexus_strdup(const char* s) {
    if (!s) return NULL;
    size_t len = strlen(s) + 1;
    char* dup = (char*)malloc(len);
    if (dup) memcpy(dup, s, len);
    return dup;
}

#define strdup nexus_strdup

// ============================================================================
// Memory Implementation
// ============================================================================

struct nexus_memory {
    uint64_t vram_budget;
    uint64_t ram_budget;
    uint64_t nvme_budget;
    char* storage_path;

    uint64_t vram_used;
    uint64_t ram_used;
    uint64_t nvme_used;

    // Simple hash table for storage
    char** keys;
    char** values;
    int capacity;
    int count;
};

nexus_memory_t* nexus_memory_create(
    uint64_t vram_budget_bytes,
    uint64_t ram_budget_bytes,
    uint64_t nvme_budget_bytes,
    const char* storage_path) {

    nexus_memory_t* mem = (nexus_memory_t*)malloc(sizeof(*mem));
    if (!mem) return NULL;

    mem->vram_budget = vram_budget_bytes;
    mem->ram_budget = ram_budget_bytes;
    mem->nvme_budget = nvme_budget_bytes;
    mem->storage_path = strdup(storage_path);

    mem->vram_used = 0;
    mem->ram_used = 0;
    mem->nvme_used = 0;

    mem->capacity = 1024;
    mem->count = 0;
    mem->keys = (char**)malloc(mem->capacity * sizeof(char*));
    mem->values = (char**)malloc(mem->capacity * sizeof(char*));

    printf("[NEXUS_SIMPLE] Memory created: VRAM=%.1f GB, RAM=%.1f GB, NVMe=%.1f GB\n",
           vram_budget_bytes / (1024.0 * 1024 * 1024),
           ram_budget_bytes / (1024.0 * 1024 * 1024),
           nvme_budget_bytes / (1024.0 * 1024 * 1024));

    return mem;
}

int nexus_memory_ingest(
    nexus_memory_t* mem,
    const char* text,
    uint32_t text_len,
    const char* namespace_id) {

    if (!mem || !text) return -1;

    // Simple storage in hash table
    if (mem->count >= mem->capacity) {
        mem->capacity *= 2;
        mem->keys = (char**)realloc(mem->keys, mem->capacity * sizeof(char*));
        mem->values = (char**)realloc(mem->values, mem->capacity * sizeof(char*));
    }

    // Create key from namespace + hash
    char key[256];
    snprintf(key, sizeof(key), "%s_%d", namespace_id, mem->count);

    mem->keys[mem->count] = strdup(key);
    mem->values[mem->count] = (char*)malloc(text_len + 1);
    memcpy(mem->values[mem->count], text, text_len);
    mem->values[mem->count][text_len] = '\0';

    mem->ram_used += text_len;
    mem->count++;

    printf("[NEXUS_SIMPLE] Ingested %d bytes into memory\n", text_len);
    return 0;
}

nexus_memory_result_t* nexus_memory_query(
    nexus_memory_t* mem,
    const char* query,
    uint32_t query_len,
    int top_k,
    const char* namespace_id) {

    nexus_memory_result_t* result = (nexus_memory_result_t*)malloc(sizeof(*result));
    if (!result) return NULL;

    // Simple substring matching for now
    result->results = (char**)malloc(top_k * sizeof(char*));
    result->relevance_scores = (uint32_t*)malloc(top_k * sizeof(uint32_t));
    result->count = 0;

    for (int i = 0; i < mem->count && result->count < top_k; ++i) {
        if (strstr(mem->values[i], query)) {
            result->results[result->count] = strdup(mem->values[i]);
            result->relevance_scores[result->count] = 100;
            result->count++;
        }
    }

    return result;
}

void nexus_memory_result_free(nexus_memory_result_t* result) {
    if (!result) return;
    for (int i = 0; i < result->count; ++i) {
        free(result->results[i]);
    }
    free(result->results);
    free(result->relevance_scores);
    free(result);
}

void nexus_memory_free(nexus_memory_t* mem) {
    if (!mem) return;
    for (int i = 0; i < mem->count; ++i) {
        free(mem->keys[i]);
        free(mem->values[i]);
    }
    free(mem->keys);
    free(mem->values);
    free(mem->storage_path);
    free(mem);
}

// ============================================================================
// Retrieval Implementation
// ============================================================================

struct nexus_retrieval {
    uint32_t embedding_dim;
    uint32_t max_docs;
    bool enable_bm25;

    uint32_t* doc_ids;
    char** texts;
    float** embeddings;
    int doc_count;
};

nexus_retrieval_t* nexus_retrieval_create(
    uint32_t embedding_dim,
    uint32_t max_docs,
    bool enable_bm25) {

    nexus_retrieval_t* ret = (nexus_retrieval_t*)malloc(sizeof(*ret));
    if (!ret) return NULL;

    ret->embedding_dim = embedding_dim;
    ret->max_docs = max_docs;
    ret->enable_bm25 = enable_bm25;
    ret->doc_count = 0;

    ret->doc_ids = (uint32_t*)malloc(max_docs * sizeof(uint32_t));
    ret->texts = (char**)malloc(max_docs * sizeof(char*));
    ret->embeddings = (float**)malloc(max_docs * sizeof(float*));

    printf("[NEXUS_SIMPLE] Retrieval index created: dim=%d, max_docs=%d\n",
           embedding_dim, max_docs);

    return ret;
}

int nexus_retrieval_add_document(
    nexus_retrieval_t* ret,
    uint32_t doc_id,
    const char* text,
    uint32_t text_len,
    const float* embeddings) {

    if (!ret || ret->doc_count >= ret->max_docs) return -1;

    ret->doc_ids[ret->doc_count] = doc_id;
    ret->texts[ret->doc_count] = (char*)malloc(text_len + 1);
    memcpy(ret->texts[ret->doc_count], text, text_len);
    ret->texts[ret->doc_count][text_len] = '\0';

    ret->embeddings[ret->doc_count] = (float*)malloc(ret->embedding_dim * sizeof(float));
    memcpy(ret->embeddings[ret->doc_count], embeddings, ret->embedding_dim * sizeof(float));

    ret->doc_count++;
    return 0;
}

nexus_retrieval_result_t* nexus_retrieval_search(
    nexus_retrieval_t* ret,
    const float* query_embedding,
    int top_k) {

    nexus_retrieval_result_t* result = (nexus_retrieval_result_t*)malloc(sizeof(*result));
    if (!result) return NULL;

    result->doc_ids = (uint32_t*)malloc(top_k * sizeof(uint32_t));
    result->scores = (float*)malloc(top_k * sizeof(float));
    result->count = 0;

    // Simple cosine similarity search (stub for demo)
    for (int i = 0; i < ret->doc_count && result->count < top_k; ++i) {
        result->doc_ids[result->count] = ret->doc_ids[i];
        result->scores[result->count] = 0.9f - (i * 0.1f);  // Fake scores
        result->count++;
    }

    return result;
}

void nexus_retrieval_result_free(nexus_retrieval_result_t* result) {
    if (!result) return;
    free(result->doc_ids);
    free(result->scores);
    free(result);
}

void nexus_retrieval_free(nexus_retrieval_t* ret) {
    if (!ret) return;
    for (int i = 0; i < ret->doc_count; ++i) {
        free(ret->texts[i]);
        free(ret->embeddings[i]);
    }
    free(ret->doc_ids);
    free(ret->texts);
    free(ret->embeddings);
    free(ret);
}

// ============================================================================
// Generation Implementation (LocalLLM Client Stub)
// ============================================================================
struct nexus_generation {
    char* endpoint_url;
    char* model_name;
    uint32_t ctx_tokens;
    uint32_t max_tokens;
};

nexus_generation_t* nexus_generation_create(
    const char* endpoint_url,
    const char* model_name,
    uint32_t ctx_tokens,
    uint32_t max_tokens) {

    nexus_generation_t* gen = (nexus_generation_t*)malloc(sizeof(*gen));
    if (!gen) return NULL;

    gen->endpoint_url = strdup(endpoint_url);
    gen->model_name = strdup(model_name);
    gen->ctx_tokens = ctx_tokens;
    gen->max_tokens = max_tokens;

    printf("[NEXUS_SIMPLE] Generation client created: endpoint=%s\n", endpoint_url);

    return gen;
}

nexus_generation_result_t* nexus_generate(
    nexus_generation_t* gen,
    const char* prompt,
    uint32_t prompt_len,
    float temperature) {

    if (!gen || !prompt) return NULL;

    nexus_generation_result_t* result = (nexus_generation_result_t*)malloc(sizeof(*result));
    if (!result) return NULL;

    // Stub implementation: return prompt with mock metrics
    // In real implementation, would call HTTP endpoint
    result->text = strdup(prompt);
    result->tokens_in = prompt_len / 4;
    result->tokens_out = prompt_len / 2;
    result->elapsed_ms = 100.0f + (rand() % 500);  // Mock latency

    printf("[NEXUS_SIMPLE] Generated %d tokens in %.0fms\n", result->tokens_out, result->elapsed_ms);

    return result;
}

void nexus_generation_result_free(nexus_generation_result_t* result) {
    if (!result) return;
    free(result->text);
    free(result);
}

void nexus_generation_free(nexus_generation_t* gen) {
    if (!gen) return;
    free(gen->endpoint_url);
    free(gen->model_name);
    free(gen);
}

// ============================================================================
// Rewriting Implementation
// ============================================================================

struct nexus_rewriting {
    nexus_generation_t* gen;
    bool enable_caching;

    char** cache_keys;
    char** cache_values;
    int cache_count;
    int cache_capacity;
};

nexus_rewriting_t* nexus_rewriting_create(
    nexus_generation_t* gen,
    bool enable_caching) {

    nexus_rewriting_t* rw = (nexus_rewriting_t*)malloc(sizeof(*rw));
    if (!rw) return NULL;

    rw->gen = gen;
    rw->enable_caching = enable_caching;
    rw->cache_count = 0;
    rw->cache_capacity = 256;
    rw->cache_keys = (char**)malloc(rw->cache_capacity * sizeof(char*));
    rw->cache_values = (char**)malloc(rw->cache_capacity * sizeof(char*));

    printf("[NEXUS_SIMPLE] Rewriting engine created\n");

    return rw;
}

static const char* style_to_instruction(enum nexus_rewrite_style style) {
    switch (style) {
        case NEXUS_REWRITE_FORMAL: return "Rewrite in formal, professional language:";
        case NEXUS_REWRITE_CASUAL: return "Rewrite in casual, friendly tone:";
        case NEXUS_REWRITE_TECHNICAL: return "Rewrite using technical terminology:";
        case NEXUS_REWRITE_CREATIVE: return "Rewrite in a creative way:";
        case NEXUS_REWRITE_SIMPLIFIED: return "Rewrite in simpler language:";
        case NEXUS_REWRITE_CONCISE: return "Rewrite as concisely as possible:";
        default: return "Improve this text:";
    }
}

nexus_rewrite_result_t* nexus_rewrite(
    nexus_rewriting_t* rw,
    const char* text,
    uint32_t text_len,
    enum nexus_rewrite_style style) {

    if (!rw || !text) return NULL;

    // Check cache
    if (rw->enable_caching) {
        for (int i = 0; i < rw->cache_count; ++i) {
            if (strcmp(rw->cache_keys[i], text) == 0) {
                nexus_rewrite_result_t* result = (nexus_rewrite_result_t*)malloc(sizeof(*result));
                result->original_text = strdup(text);
                result->rewritten_text = strdup(rw->cache_values[i]);
                result->tokens_in = text_len / 4;
                result->tokens_out = strlen(rw->cache_values[i]) / 4;
                result->elapsed_ms = 0.0f;
                result->quality_score = 0.95f;
                return result;
            }
        }
    }

    // Build rewrite prompt
    char prompt[2048];
    const char* instruction = style_to_instruction(style);
    snprintf(prompt, sizeof(prompt), "%s\n\n%s", instruction, text);

    // Generate rewrite
    nexus_generation_result_t* gen_result = nexus_generate(rw->gen, prompt, strlen(prompt), 0.7f);

    // Build result
    nexus_rewrite_result_t* result = (nexus_rewrite_result_t*)malloc(sizeof(*result));
    result->original_text = strdup(text);
    result->rewritten_text = strdup(gen_result->text);
    result->tokens_in = gen_result->tokens_in;
    result->tokens_out = gen_result->tokens_out;
    result->elapsed_ms = gen_result->elapsed_ms;
    result->quality_score = 0.85f;

    // Cache result
    if (rw->enable_caching && rw->cache_count < rw->cache_capacity) {
        rw->cache_keys[rw->cache_count] = strdup(text);
        rw->cache_values[rw->cache_count] = strdup(result->rewritten_text);
        rw->cache_count++;
    }

    nexus_generation_result_free(gen_result);
    return result;
}

void nexus_rewrite_result_free(nexus_rewrite_result_t* result) {
    if (!result) return;
    free(result->original_text);
    free(result->rewritten_text);
    free(result);
}

void nexus_rewriting_free(nexus_rewriting_t* rw) {
    if (!rw) return;
    for (int i = 0; i < rw->cache_count; ++i) {
        free(rw->cache_keys[i]);
        free(rw->cache_values[i]);
    }
    free(rw->cache_keys);
    free(rw->cache_values);
    free(rw);
}

// ============================================================================
// Main Engine
// ============================================================================

nexus_engine_t* nexus_engine_create(
    const char* llm_endpoint,
    const char* storage_path,
    uint64_t vram_budget,
    uint64_t ram_budget,
    uint64_t nvme_budget) {

    nexus_engine_t* engine = (nexus_engine_t*)malloc(sizeof(*engine));
    if (!engine) return NULL;

    printf("[NEXUS_SIMPLE] ===== Nexus Simple Engine Initialization =====\n");
    printf("[NEXUS_SIMPLE] LLM Endpoint: %s\n", llm_endpoint);
    printf("[NEXUS_SIMPLE] Storage: %s\n", storage_path);
    printf("[NEXUS_SIMPLE] Budget: %.1f GB VRAM, %.1f GB RAM, %.1f GB NVMe\n",
           vram_budget / (1024.0 * 1024 * 1024),
           ram_budget / (1024.0 * 1024 * 1024),
           nvme_budget / (1024.0 * 1024 * 1024));

    engine->memory = nexus_memory_create(vram_budget, ram_budget, nvme_budget, storage_path);
    engine->retrieval = nexus_retrieval_create(384, 1000, true);  // 384-dim embeddings, 1000 docs
    engine->generation = nexus_generation_create(llm_endpoint, "local-model", 2048, 256);
    engine->rewriting = nexus_rewriting_create(engine->generation, true);

    printf("[NEXUS_SIMPLE] ===== Engine Ready =====\n");

    return engine;
}

nexus_memory_t* nexus_engine_get_memory(nexus_engine_t* engine) {
    return engine ? engine->memory : NULL;
}

nexus_retrieval_t* nexus_engine_get_retrieval(nexus_engine_t* engine) {
    return engine ? engine->retrieval : NULL;
}

nexus_generation_t* nexus_engine_get_generation(nexus_engine_t* engine) {
    return engine ? engine->generation : NULL;
}

nexus_rewriting_t* nexus_engine_get_rewriting(nexus_engine_t* engine) {
    return engine ? engine->rewriting : NULL;
}

void nexus_engine_free(nexus_engine_t* engine) {
    if (!engine) return;

    nexus_memory_free(engine->memory);
    nexus_retrieval_free(engine->retrieval);
    nexus_rewriting_free(engine->rewriting);
    nexus_generation_free(engine->generation);

    free(engine);
}
