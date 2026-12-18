#pragma once
#include "flow_bridge.hpp"
#include <llama.h>

namespace nexus::next::bridge {
// The owner is the llama context in this session. No handle survives the context.
struct LlamaSlots {
    static constexpr int version=1;
    using Context=llama_context;
    using Slot=llama_batch_ext;
    struct Close {
        void operator()(Slot* batch) const noexcept {llama_batch_ext_free(batch);}
    };
    using Handle=std::unique_ptr<Slot,Close>;
    Handle open(Context* owner) const {return Handle(llama_batch_ext_init(owner));}
};
using InputArena=input::Arena<LlamaSlots>;
}
