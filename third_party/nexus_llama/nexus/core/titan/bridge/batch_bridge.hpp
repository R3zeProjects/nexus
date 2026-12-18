#pragma once
#include "nexus_next/batch.hpp"
#include "llama-batch.h"
#include <stdexcept>

namespace nexus::next::bridge {
namespace packets=::nexus::next::v1::batch;
#ifdef NEXT_BITS
using BatchRule=packets::Grouped;
#else
using BatchRule=packets::Sequential;
#endif
static_assert(packets::StorageV1<llama_batch_ext>);
static_assert(std::same_as<llama_token,packets::Id> && std::same_as<llama_pos,packets::Id>);

inline std::int32_t prepare(llama_batch_ext* slot,const packets::Request& frame) {
    if (!slot) return -1;
    return packets::fill<BatchRule>(*slot,frame);
}

// Scope: one already prepared batch. Never retained by a background producer.
template<class Window,class Guard>
class ComputePort final:public packets::ComputeV1 {
    llama_context* context_;
    llama_batch_ext* slot_;
    Window* dense_;
    Window* experts_;
    Guard& guard_;
public:
    ComputePort(llama_context* context,llama_batch_ext* slot,Window* dense,Window* experts,Guard& guard)
        :context_(context),slot_(slot),dense_(dense),experts_(experts),guard_(guard) {}
    bool prepared(const packets::Request& frame) const noexcept override {
        return context_ && slot_ && packets::matches<BatchRule>(*slot_,frame);
    }
    void clear_errors() noexcept override {
        if (experts_) experts_->clear_error();
        if (dense_) dense_->clear_error();
    }
    int process() override {return llama_process(context_,LLAMA_PROCESS_TYPE_DECODE,slot_);}
    std::string dense_error() const override {
        return dense_ && dense_->last_error()?dense_->dense_error():std::string{};
    }
    std::string expert_error() const override {
        const auto* cause=experts_?experts_->last_error():nullptr;
        return cause?cause:std::string{};
    }
    void sync() override {llama_synchronize(context_);}
    void control() override {guard_.control();}
};
} // namespace nexus::next::bridge
