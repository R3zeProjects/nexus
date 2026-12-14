#pragma once
#include "budget_bridge.hpp"
#include "nexus_next/state.hpp"
#include <llama.h>
#include <cstring> // source compatibility for the public prefix-delta header's clients
#define XXH_INLINE_ALL
#include "xxhash.h"
#undef XXH_INLINE_ALL

namespace nexus::next::bridge {
namespace hist=::nexus::next::v1::history;
struct ProcessHash {
    static constexpr int version=1;
    [[nodiscard]] static std::uint64_t of(hist::BytesView bytes) noexcept {
        return XXH3_64bits(bytes.data(),bytes.size());
    }
};
#ifdef NEXT_BITS
using PrefixPolicy=hist::BlockPrefix;
#else
using PrefixPolicy=hist::ScalarPrefix;
#endif
using History=hist::Controller<PrefixPolicy,ProcessHash>;

// All C API references and the room callback are borrowed for one synchronous operation.
template<class Room>
class StateIo final:public hist::StateV1 {
    llama_context* ctx_;
    llama_memory_t memory_;
    Room room_;
public:
    StateIo(llama_context* ctx,llama_memory_t memory,Room room_fn)
        :ctx_(ctx),memory_(memory),room_(std::move(room_fn)) {}
    std::size_t length() const override {return llama_state_seq_get_size(ctx_,0);}
    std::size_t room() const override {return room_();}
    std::size_t save(std::span<std::uint8_t> out) override {
        return llama_state_seq_get_data(ctx_,out.data(),out.size(),0);
    }
    std::size_t restore(hist::BytesView bytes) override {
        return llama_state_seq_set_data(ctx_,bytes.data(),bytes.size(),0);
    }
    std::int64_t first() const override {return llama_memory_seq_pos_min(memory_,0);}
    std::int64_t last() const override {return llama_memory_seq_pos_max(memory_,0);}
    bool remove_after(std::size_t retained) override {
        return retained<=hist::max_tokens && llama_memory_seq_rm(memory_,0,static_cast<llama_pos>(retained),-1);
    }
    void synchronize_and_clear() noexcept override {
        if (ctx_) llama_synchronize(ctx_);
        if (memory_) llama_memory_clear(memory_,false);
    }
};
} // namespace nexus::next::bridge

namespace nx {
using Tokens=::nexus::next::v1::TextIds;
inline constexpr std::uint64_t MiB=UINT64_C(1048576);
using Answer=::nexus::next::v1::history::Response;
using Answers=::nexus::next::v1::history::Answers;
using Snapshot=::nexus::next::v1::history::Raw;
using Snapshots=::nexus::next::v1::history::Snapshots;
using Image=::nexus::next::v1::history::Image;
using PrefixDelta=::nexus::next::v1::history::Archive<
    ::nexus::next::bridge::PrefixPolicy,::nexus::next::bridge::ProcessHash>;
inline std::uint64_t safe_cap(std::uint64_t request,std::uint64_t available,
                              std::uint64_t reserve,std::uint64_t scratch) noexcept {
    using M=::nexus::next::v1::MiB;
    return ::nexus::next::bridge::Cap::cap(M{request},M{available},M{reserve},M{scratch}).count();
}
} // namespace nx
