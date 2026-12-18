#include "nexus_next/batch.hpp"
#include <functional>
#include <stdexcept>

namespace nexus::next::v1::batch {
bool Sequential::accepts(Ids ids,Id vocabulary) noexcept {
    if (vocabulary<=0 || ids.empty()) return false;
    for (auto id:ids) if (id<0 || id>=vocabulary) return false;
    return true;
}

bool Grouped::accepts(Ids ids,Id vocabulary) noexcept {
    if (vocabulary<=0 || ids.empty()) return false;
    // Negative signed IDs become large unsigned values above any legal vocabulary.
    const auto limit=static_cast<std::uint32_t>(vocabulary);
    std::size_t at=0;
    while (ids.size()-at>=8) {
        std::uint32_t top=0;
        for (std::size_t i=0;i<8;++i) top=std::max(top,static_cast<std::uint32_t>(ids[at+i]));
        if (top>=limit) return false;
        at+=8;
    }
    for (auto id:ids.subspan(at)) if (static_cast<std::uint32_t>(id)>=limit) return false;
    return true;
}

bool geometry(const Request& frame,Shape shape) noexcept {
    constexpr auto max=static_cast<std::size_t>(std::numeric_limits<Id>::max());
    const auto n=frame.ids.size();
    return shape.sequences>0 && shape.vocabulary>0 && n>0 && n<=shape.capacity && n<=max &&
           (frame.outputs==Outputs::none || frame.outputs==Outputs::last || frame.outputs==Outputs::all) &&
           frame.first<=max && n-1<=max-frame.first;
}

namespace {
bool overlaps(Ids input,Ids active) noexcept {
    if (input.empty() || active.empty()) return false;
    const std::less<const Id*> less;
    return less(input.data(),active.data()+active.size()) && less(active.data(),input.data()+input.size());
}

void preflight(const Request& frame,Limits limits,Ids active) {
    if (frame.first!=active.size()) throw std::runtime_error("input_order");
    if (!limits.batch || limits.batch>65536 || limits.batch>limits.context || limits.context>(1U<<20U) ||
        frame.ids.empty() || frame.ids.size()>limits.batch)
        throw std::invalid_argument("invalid_batch_geometry");
    if (frame.first>limits.context || frame.ids.size()>limits.context-frame.first)
        throw std::invalid_argument("context_exceeded");
    if (overlaps(frame.ids,active)) throw std::invalid_argument("batch_alias");
}
} // namespace

void submit(ComputeV1& port,const Request& frame,Limits limits,std::vector<Id>& active) {
    preflight(frame,limits,active);
    if (!port.prepared(frame)) throw std::runtime_error("batch_rejected");

    const auto total=active.size()+frame.ids.size();
    if (total>active.capacity()) {
        // The current capacity must be below total <= context, hence doubling is safe.
        const auto goal=std::max(total,std::min(limits.context,active.capacity()*2));
        active.reserve(goal);
    }
    port.clear_errors();
    const int rc=port.process();
    if (rc!=0) {
        if (auto msg=port.dense_error();!msg.empty()) throw std::runtime_error(msg);
        if (auto msg=port.expert_error();!msg.empty()) throw std::runtime_error(msg);
    } else if (limits.sync) {
        port.sync();
    }
    port.control();
    if (rc==1) throw std::runtime_error("kv_capacity");
    if (rc!=0) throw std::runtime_error("decode_failed:"+std::to_string(rc));
    active.insert(active.end(),frame.ids.begin(),frame.ids.end());
}
} // namespace nexus::next::v1::batch
