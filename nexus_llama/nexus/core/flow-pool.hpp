#pragma once
#include "flow-policy.hpp"
#include <memory>
#include <new>
#include <vector>
#include <llama.h>
#include "nexus-text-batch.h"

namespace nx {
// Each slot is private to one producer or to the context thread, never both.
// This arena is owned by one Engine. begin() and drop() run with no jobs alive.
class FlowPool {
    using Slot=std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>;
    std::vector<Slot> slots;
public:
    size_t created=0;
    void drop() noexcept { slots.clear(); }
    void begin(llama_context * ctx,size_t count) {
        if (!count || count > max_input_slots) throw std::invalid_argument("flow_arena_size");
        created=0;
        while (slots.size()>count) slots.pop_back();
        while (slots.size()<count) {
            Slot s(llama_batch_ext_init(ctx),llama_batch_ext_free);
            if (!s) throw std::bad_alloc();
            slots.push_back(std::move(s));
            ++created;
        }
    }
    llama_batch_ext * get(size_t slot) const { return slots.at(slot).get(); }
};
} // namespace nx
