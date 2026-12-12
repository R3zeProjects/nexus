#include "nexus_simple.h"
#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace {
template<typename T> T * allocate(size_t n = 1) {
    return static_cast<T *>(std::calloc(n, sizeof(T)));
}

char * copy_text(const std::string & text) {
    auto * p = allocate<char>(text.size() + 1);
    if (p) std::memcpy(p, text.data(), text.size());
    return p;
}

bool valid(const char * text, uint32_t length) {
    return text && length && std::memchr(text, 0, length) == nullptr;
}

std::vector<float> unit(const float * data, uint32_t dim) {
    double sum = 0;
    for (uint32_t i = 0; i < dim; ++i) sum += double(data[i]) * data[i];
    if (!std::isfinite(sum) || sum == 0) return {};
    const double scale = 1.0 / std::sqrt(sum);
    std::vector<float> result(dim);
    for (uint32_t i = 0; i < dim; ++i) result[i] = float(data[i] * scale);
    return result;
}
} // namespace

// In-memory, namespace-isolated substring store. No implicit disk or GPU I/O.
struct nexus_memory {
    std::mutex guard;
    std::list<std::pair<std::string, std::string>> docs;
    uint64_t remaining = 0;
};

nexus_memory_t * nexus_memory_create(uint64_t, uint64_t ram, uint64_t, const char *) try {
    auto mem = std::make_unique<nexus_memory>();
    mem->remaining = ram;
    return mem.release();
} catch (...) { return nullptr; }

int nexus_memory_ingest(nexus_memory_t * mem, const char * text, uint32_t len, const char * ns) try {
    if (!mem || !ns || !valid(text, len)) return -1;
    const uint64_t cost = uint64_t(len) + std::strlen(ns) + 2;
    std::lock_guard<std::mutex> lock(mem->guard);
    if (cost > mem->remaining) return -1;
    mem->docs.emplace_front(ns, std::string(text, len));
    mem->remaining -= cost;
    return 0;
} catch (...) { return -1; }

nexus_memory_result_t * nexus_memory_query(nexus_memory_t * mem, const char * query,
                                          uint32_t len, int k, const char * ns) try {
    if (!mem || !ns || k < 1 || !valid(query, len)) return nullptr;
    std::string needle(query, len);
    std::lock_guard<std::mutex> lock(mem->guard);
    size_t cap = std::min<size_t>(k, mem->docs.size());
    std::unique_ptr<nexus_memory_result_t, decltype(&nexus_memory_result_free)>
        out(allocate<nexus_memory_result_t>(), nexus_memory_result_free);
    if (!out || !cap) return out.release();
    out->results = allocate<char *>(cap);
    out->relevance_scores = allocate<uint32_t>(cap);
    if (!out->results || !out->relevance_scores) return nullptr;
    for (const auto & doc : mem->docs) {
        if (doc.first != ns || doc.second.find(needle) == std::string::npos) continue;
        char * hit = copy_text(doc.second);
        if (!hit) return nullptr;
        out->results[out->count] = hit;
        out->relevance_scores[out->count++] = doc.second == needle ? 100 : 1;
        if (out->count == k) break;
    }
    return out.release();
} catch (...) { return nullptr; }

void nexus_memory_result_free(nexus_memory_result_t * p) {
    if (!p) return;
    for (int i = 0; i < p->count; ++i) std::free(p->results[i]);
    std::free(p->results);
    std::free(p->relevance_scores);
    std::free(p);
}
void nexus_memory_free(nexus_memory_t * p) { delete p; }

struct nexus_retrieval {
    std::mutex guard;
    uint32_t dim = 0, limit = 0;
    std::vector<std::pair<uint32_t, std::vector<float>>> docs;
};

nexus_retrieval_t * nexus_retrieval_create(uint32_t dim, uint32_t max_docs, bool) try {
    if (!dim || !max_docs) return nullptr;
    auto r = std::make_unique<nexus_retrieval>();
    r->dim = dim;
    r->limit = max_docs;
    return r.release();
} catch (...) { return nullptr; }

int nexus_retrieval_add_document(nexus_retrieval_t * r, uint32_t id, const char * text,
                                 uint32_t len, const float * embedding) try {
    if (!r || !embedding || !valid(text, len)) return -1;
    auto norm = unit(embedding, r->dim);
    if (norm.empty()) return -1;
    std::lock_guard<std::mutex> lock(r->guard);
    for (auto & doc : r->docs) {
        if (doc.first == id) {
            doc.second = std::move(norm);
            return 0;
        }
    }
    if (r->docs.size() >= r->limit) return -1;
    r->docs.emplace_back(id, std::move(norm));
    return 0;
} catch (...) { return -1; }

nexus_retrieval_result_t * nexus_retrieval_search(nexus_retrieval_t * r, const float * embedding, int k) try {
    if (!r || !embedding || k < 1) return nullptr;
    auto query = unit(embedding, r->dim);
    if (query.empty()) return nullptr;
    std::lock_guard<std::mutex> lock(r->guard);
    const size_t limit = std::min<size_t>(k, r->docs.size());
    using Hit = std::pair<double, uint32_t>;
    std::vector<Hit> hits;
    hits.reserve(limit + 1);
    // Keep a max heap of (negative cosine, id) for deterministic top-k.
    for (const auto & doc : r->docs) {
        double dot = std::inner_product(doc.second.begin(), doc.second.end(), query.begin(), 0.0);
        hits.emplace_back(-std::clamp(dot, -1.0, 1.0), doc.first);
        std::push_heap(hits.begin(), hits.end());
        if (hits.size() > limit) {
            std::pop_heap(hits.begin(), hits.end());
            hits.pop_back();
        }
    }
    std::sort_heap(hits.begin(), hits.end());
    auto * out = allocate<nexus_retrieval_result_t>();
    if (!out || !limit) return out;
    out->doc_ids = allocate<uint32_t>(limit);
    out->scores = allocate<float>(limit);
    if (!out->doc_ids || !out->scores) {
        nexus_retrieval_result_free(out);
        return nullptr;
    }
    for (const auto & hit : hits) {
        out->doc_ids[out->count] = hit.second;
        out->scores[out->count++] = float(-hit.first);
    }
    return out;
} catch (...) { return nullptr; }

void nexus_retrieval_result_free(nexus_retrieval_result_t * p) {
    if (!p) return;
    std::free(p->doc_ids);
    std::free(p->scores);
    std::free(p);
}
void nexus_retrieval_free(nexus_retrieval_t * p) { delete p; }

struct nexus_generation {
    std::string base, path, model;
    uint32_t max_tokens;
};

nexus_generation_t * nexus_generation_create(const char * endpoint, const char * model,
                                             uint32_t ctx, uint32_t tokens) try {
    if (!endpoint || !model || !*model || !tokens || ctx <= tokens) return nullptr;
    std::string url(endpoint);
    if (url.compare(0, 7, "http://") != 0 && url.compare(0, 8, "https://") != 0) return nullptr;
    size_t pos = url.find('/', url.find("://") + 3);
    auto g = std::make_unique<nexus_generation>();
    g->base = url.substr(0, pos);
    g->path = pos == std::string::npos ? "/" : url.substr(pos);
    if (g->path == "/" || g->path == "/v1" || g->path == "/v1/") g->path = "/v1/chat/completions";
    g->model = model;
    g->max_tokens = tokens;
    return g.release();
} catch (...) { return nullptr; }

nexus_generation_result_t * nexus_generate(nexus_generation_t * g, const char * prompt,
                                          uint32_t len, float temperature) try {
    if (!g || !valid(prompt, len) || !std::isfinite(temperature) || temperature < 0) return nullptr;
    json body = {
        {"model", g->model}, {"max_tokens", g->max_tokens}, {"temperature", temperature},
        {"cache_prompt", true}, {"stream", false}, {"chat_template_kwargs", {{"enable_thinking", false}}},
        {"messages", json::array({{{"role", "user"}, {"content", std::string(prompt, len)}}})}
    };
    httplib::Client cli(g->base);
    cli.set_connection_timeout(5);
    cli.set_read_timeout(180);
    const auto start = std::chrono::steady_clock::now();
    auto response = cli.Post(g->path, body.dump(), "application/json");
    if (!response || response->status != 200) return nullptr;
    const auto data = json::parse(response->body);
    const auto & choice = data.at("choices").at(0);
    if (choice.value("finish_reason", "stop") != "stop") return nullptr;
    const auto answer = choice.at("message").at("content").get<std::string>();
    if (answer.find_first_not_of(" \n\t\r") == std::string::npos || answer.find('\0') != std::string::npos) return nullptr;
    const auto usage = data.value("usage", json::object());
    const auto input = usage.value("prompt_tokens", 0u);
    const auto output = usage.value("completion_tokens", 0u);
    auto * result = allocate<nexus_generation_result_t>();
    if (!result) return nullptr;
    result->text = copy_text(answer);
    if (!result->text) {
        std::free(result);
        return nullptr;
    }
    result->tokens_in = input;
    result->tokens_out = output;
    result->elapsed_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
} catch (...) { return nullptr; }

void nexus_generation_result_free(nexus_generation_result_t * p) {
    if (p) std::free(p->text);
    std::free(p);
}
void nexus_generation_free(nexus_generation_t * p) { delete p; }

struct nexus_rewriting {
    std::mutex guard;
    nexus_generation_t * gen;
    bool cache;
    std::list<std::pair<std::string, std::string>> lru;
};

nexus_rewriting_t * nexus_rewriting_create(nexus_generation_t * gen, bool cache) try {
    if (!gen) return nullptr;
    auto rw = std::make_unique<nexus_rewriting>();
    rw->gen = gen;
    rw->cache = cache;
    return rw.release();
} catch (...) { return nullptr; }

nexus_rewrite_result_t * nexus_rewrite(nexus_rewriting_t * rw, const char * text, uint32_t len,
                                       enum nexus_rewrite_style style) try {
    static const char * styles[] = {"formal", "casual", "technical", "creative", "simple", "concise"};
    if (!rw || !valid(text, len) || unsigned(style) >= 6) return nullptr;
    const std::string source(text, len);
    std::string prompt = std::string("Rewrite in a ") + styles[style] +
        " style. Preserve names, numbers, language and meaning. Return only the revised wording.\n\n" + source;
    if (prompt.size() > UINT32_MAX) return nullptr;
    std::lock_guard<std::mutex> lock(rw->guard);
    std::string answer;
    std::unique_ptr<nexus_generation_result_t, decltype(&nexus_generation_result_free)>
        generated(nullptr, nexus_generation_result_free);
    for (auto it = rw->lru.begin(); it != rw->lru.end(); ++it) {
        if (it->first == prompt) {
            answer = it->second;
            rw->lru.splice(rw->lru.begin(), rw->lru, it);
            break;
        }
    }
    if (answer.empty()) {
        generated.reset(nexus_generate(rw->gen, prompt.data(), uint32_t(prompt.size()), 0));
        if (!generated) return nullptr;
        answer = generated->text;
        if (rw->cache && prompt.size() + answer.size() <= 65536) {
            rw->lru.emplace_front(prompt, answer);
            if (rw->lru.size() > 64) rw->lru.pop_back();
        }
    }
    auto * out = allocate<nexus_rewrite_result_t>();
    if (!out) return nullptr;
    out->original_text = copy_text(source);
    out->rewritten_text = copy_text(answer);
    if (!out->original_text || !out->rewritten_text) {
        nexus_rewrite_result_free(out);
        return nullptr;
    }
    // Zero elapsed and token counts on cache hits; quality is unmeasured.
    out->quality_score = std::numeric_limits<float>::quiet_NaN();
    if (generated) {
        out->tokens_in = generated->tokens_in;
        out->tokens_out = generated->tokens_out;
        out->elapsed_ms = generated->elapsed_ms;
    }
    return out;
} catch (...) { return nullptr; }

void nexus_rewrite_result_free(nexus_rewrite_result_t * p) {
    if (!p) return;
    std::free(p->original_text);
    std::free(p->rewritten_text);
    std::free(p);
}
void nexus_rewriting_free(nexus_rewriting_t * p) { delete p; }

nexus_engine_t * nexus_engine_create(const char * endpoint, const char * storage, uint64_t gpu,
                                     uint64_t ram, uint64_t disk) {
    auto * e = allocate<nexus_engine_t>();
    if (!e) return nullptr;
    e->memory = nexus_memory_create(gpu, ram, disk, storage);
    e->retrieval = nexus_retrieval_create(384, 1000, false);
    e->generation = nexus_generation_create(endpoint, "local-model", 2048, 256);
    e->rewriting = nexus_rewriting_create(e->generation, true);
    if (!e->memory || !e->retrieval || !e->generation || !e->rewriting) {
        nexus_engine_free(e);
        return nullptr;
    }
    return e;
}

nexus_memory_t * nexus_engine_get_memory(nexus_engine_t * e) { return e ? e->memory : nullptr; }
nexus_retrieval_t * nexus_engine_get_retrieval(nexus_engine_t * e) { return e ? e->retrieval : nullptr; }
nexus_generation_t * nexus_engine_get_generation(nexus_engine_t * e) { return e ? e->generation : nullptr; }
nexus_rewriting_t * nexus_engine_get_rewriting(nexus_engine_t * e) { return e ? e->rewriting : nullptr; }

void nexus_engine_free(nexus_engine_t * e) {
    if (!e) return;
    nexus_rewriting_free(e->rewriting);
    nexus_generation_free(e->generation);
    nexus_retrieval_free(e->retrieval);
    nexus_memory_free(e->memory);
    std::free(e);
}
