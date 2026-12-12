#pragma once
#include "policy.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace nx {
// Stateless prompt lookup: a candidate, never an answer. The current request is the
// only source. Matching the newest longest suffix in a bounded window also handles
// periodic continuations and does not retain private prompts across requests.
struct Candidate {
    std::array<int32_t,32> ids{};
    size_t count = 1;      // anchor is always a real token, never a guess
    size_t match = 0;
};

inline Candidate propose(const Tokens & evaluated, int32_t anchor, size_t max_extra, size_t min_match) {
    Candidate c;
    c.ids[0] = anchor;
    if (!max_extra || min_match < 2 || evaluated.size() < min_match) return c;
    max_extra = std::min(max_extra,c.ids.size()-1);
    const size_t n = evaluated.size();
    const auto at = [&](size_t i) { return i==n ? anchor : evaluated[i]; };
    const size_t floor = n > 4096 ? n-4096 : 0;
    const size_t max_match = std::min<size_t>(16,n);
    size_t source = 0;
    for (size_t j=n; j>floor;) {
        --j;
        if (evaluated[j]!=anchor) continue;
        size_t k=1;
        while (k<max_match && k<=j && evaluated[j-k]==evaluated[n-k]) ++k;
        if (k>=min_match && k>c.match) {
            c.match = k;
            source = j+1;
            if (k==max_match) break;
        }
    }
    if (!c.match) return c;
    const size_t period = n+1-source;
    for (size_t k=0;k<max_extra;++k) c.ids[c.count++] = at(source+k%period);
    return c;
}

struct VerifyStats {
    uint64_t batches = 0, proposed = 0, accepted = 0, discarded = 0;
    uint64_t replayed = 0, forward_calls = 0, rows = 0;
    size_t cooldown = 0, misses = 0;
    void record(size_t guesses, size_t kept) {
        ++batches;
        proposed += guesses;
        accepted += kept;
        discarded += guesses-kept;
        if (kept == 0) {
            // Back off promptly on prose. Never change sampling policy.
            ++misses;
            cooldown = std::min<size_t>(32, 2*misses);
        } else {
            misses = 0;
            cooldown = 0;
        }
    }
};
} // namespace nx
