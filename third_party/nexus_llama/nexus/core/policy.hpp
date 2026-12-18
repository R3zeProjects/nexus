#pragma once

#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <list>
#include <string>
#include <utility>
#include <vector>

namespace nx {
using Tokens = std::vector<int32_t>;
constexpr uint64_t MiB = UINT64_C(1048576);

inline uint64_t safe_cap(uint64_t request, uint64_t free, uint64_t reserve, uint64_t scratch) {
    if (free <= reserve || free - reserve <= scratch) return 0;
    return std::min(request, free - reserve - scratch);
}

// One in-process model, one deterministic sampling mode. The namespace, full
// *token* sequence and requested output length are part of every answer key.
struct Answer {
    Tokens input, output;
    std::string text, finish;
    int limit = 0;
    size_t bytes() const {
        return sizeof(*this) + sizeof(int32_t)*(input.capacity()+output.capacity()) +
               text.capacity() + finish.capacity();
    }
};

class Answers {
    std::list<Answer> values;
    size_t budget, used = 0;
public:
    explicit Answers(size_t bytes) : budget(bytes) {}
    const Answer * get(const Tokens & ids, int limit) {
        for (auto it = values.begin(); it != values.end(); ++it) {
            if (it->limit != limit || it->input != ids) continue;
            values.splice(values.begin(), values, it);
            return &values.front();
        }
        return nullptr;
    }
    void store(Answer a) {
        const size_t cost = a.bytes();
        if (cost > budget) return;
        while (!values.empty() && (used > budget - cost || values.size() >= 128)) {
            used -= values.back().bytes();
            values.pop_back();
        }
        values.push_front(std::move(a));
        used += cost;
    }
    void clear() { values.clear(); used = 0; }
    size_t bytes() const { return used; }
};

struct Snapshot {
    Tokens ids;
    std::vector<uint8_t> state;
    uint64_t stamp;
    size_t bytes() const {
        return sizeof(*this) + sizeof(int32_t)*ids.capacity() + state.capacity();
    }
};

// One history branch. Keep a root and a rotating set of leaves, never a state
// for a divergent prompt. The hard bound applies to retained snapshot payloads.
class Snapshots {
    std::vector<Snapshot> items;
    size_t budget, slots, used = 0;
    uint64_t clock = 0;
    void drop(size_t i) {
        used -= items[i].bytes();
        items.erase(items.begin()+i);
    }
public:
    Snapshots(size_t bytes, size_t count) : budget(bytes), slots(count) {}
    bool enabled() const { return budget && slots; }
    void filter(const Tokens & prompt) {
        while (!items.empty()) {
            const auto & ids = items.back().ids;
            if (ids.size() < prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin())) break;
            drop(items.size()-1);
        }
    }
    const Snapshot * best() {
        if (items.empty()) return nullptr;
        items.back().stamp = ++clock;
        return &items.back();
    }
    bool reserve(size_t n, size_t bytes) {
        if (!enabled() || !bytes || bytes > budget || budget - bytes < sizeof(Snapshot) ||
            n > (budget - bytes - sizeof(Snapshot)) / sizeof(int32_t)) return false;
        if (!items.empty() && n <= items.back().ids.size()) return false;
        const size_t cost = bytes + sizeof(Snapshot) + n*sizeof(int32_t);
        // Keep the shared root if it fits together with the new leaf.
        if (slots >= 2 && !items.empty() && items.front().bytes() > budget - cost) return false;
        while (items.size() >= slots || used > budget - cost) {
            std::vector<uint64_t> stamps;
            for (const auto & x : items) stamps.push_back(x.stamp);
            drop(strata::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), slots));
        }
        return true;
    }
    bool commit(Snapshot s) {
        const size_t cost = s.bytes();
        if (!enabled() || s.state.empty() || cost > budget - used || items.size() >= slots) return false;
        if (!items.empty()) {
            const auto & prior = items.back().ids;
            if (prior.size() >= s.ids.size() || !std::equal(prior.begin(), prior.end(), s.ids.begin())) return false;
        }
        s.stamp = ++clock;
        items.push_back(std::move(s));
        used += cost;
        return true;
    }
    size_t bytes() const { return used; }
    size_t size() const { return items.size(); }
    uint64_t full_bytes() const {
        uint64_t sum=0;
        for (const auto & x:items) sum+=x.state.size();
        return sum;
    }
    void clear() { items.clear(); used = 0; }
};
} // namespace nx
