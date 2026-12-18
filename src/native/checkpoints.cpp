#include "checkpoints.hpp"
#include "decoder_detail.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <utility>

namespace titan::decoder::v1::detail {
namespace {
static_assert(sizeof(Token)==4 && sizeof(float)==4 && max_context<65536);
static_assert(sizeof(CheckpointState)==8 && max_budget<(Count{1}<<32));
using E=Error;

bool begins(Prompt input,Prompt key) noexcept {
    return input.size()>key.size() && std::ranges::equal(input.first(key.size()),key);
}
void copy(std::span<const float> from,float* dest,std::stop_token stop) {
    constexpr Count block=16384;
    for (Count at=0;at<from.size();at+=block) {
        checkpoint(stop);
        const Count n=std::min(block,from.size()-at);
        std::memcpy(dest+at,from.data()+at,n*sizeof(float));
    }
}
} // namespace

// Filtering removes only suffixes. Only the newest survivor can be
// restored, so insertion order is also LRU order among the remaining leaves.
Count oldest_leaf(Lengths lengths) noexcept {return lengths.size()<2 ? 0 : 1;}
Count scan_leaf(Lengths lengths) noexcept {
    if (lengths.size()<2) return 0;
    Count oldest=1;
    for (Count i=2;i<lengths.size();++i) if (lengths[i]<lengths[oldest]) oldest=i;
    return oldest;
}
Journal::Journal(Checkpoints config,ArchivePolicy policy):config_(config),policy_(policy) {
    ensure(config.bytes && config.bytes<=max_budget && config.slots &&
           config.slots<=chain_.list.size() && config.stride && config.stride<=262144 &&
           policy.victim && policy.copy,E::invalid_limits);
    ensure(config.bytes>=sizeof(Journal),E::budget_exhausted);
}
Count Journal::price(Count length,Count values,Count room) noexcept {
    if (!length || length>max_context || !values || room>max_budget) return 0;
    const auto row=room/length;
    if (row<sizeof(Token) || values>(row-sizeof(Token))/sizeof(float)) return 0;
    return length*(sizeof(Token)+values*sizeof(float));
}
void Journal::drop(Count index) noexcept {
    auto& [list,n,used]=chain_;
    used-=list[index].cost;
    for (Count i=index+1;i<n;++i) list[i-1]=std::move(list[i]);
    list[--n]={};
}
void Journal::filter(Prompt prompt) noexcept {
    while (chain_.count && !begins(prompt,chain_.list[chain_.count-1].key())) drop(chain_.count-1);
}
void Journal::clear() noexcept {
    published_.store({},std::memory_order_release);
    while (chain_.count) drop(chain_.count-1);
}
void Journal::publish() noexcept {
    const auto& [list,n,used]=chain_;
    const auto latest=n ? list[n-1].size : 0;
    published_.store({static_cast<std::uint32_t>(used),static_cast<std::uint16_t>(n),
                      static_cast<std::uint16_t>(latest)},std::memory_order_release);
}
bool Journal::make_room(Count cost) {
    const auto remaining=config_.bytes-sizeof(Journal)-cost;
    auto& [list,n,used]=chain_;
    if (config_.slots>1 && n && list[0].cost>remaining) return false;
    while (n>=config_.slots || used>remaining) {
        std::array<std::uint16_t,64> lengths{};
        for (Count i=0;i<n;++i) lengths[i]=static_cast<std::uint16_t>(list[i].size);
        const auto keys=Lengths{lengths}.first(n);
        const auto chosen=policy_.victim(keys);
        ensure(chosen<n && chosen==oldest_leaf(keys),E::internal_error);
        drop(chosen);
    }
    return true;
}
bool Journal::capture(const Prefix& live,std::stop_token stop) {
    checkpoint(stop);
    auto& [list,n,used]=chain_;
    const Count size=live.size(),width=live.width();
    const auto cost=price(size,width,config_.bytes-sizeof(Journal));
    if (!cost || (n && size<=list[n-1].size)) return false;
    if (n) ensure(begins(live.ids(),list[n-1].key()) && list[n-1].width==width,E::internal_error);
    if (!make_room(cost)) return false;
    try {
        Entry e{std::make_unique_for_overwrite<Token[]>(size),policy_.copy(size*width),size,width,cost};
        if (!e.data) throw std::bad_alloc{};
        std::ranges::copy(live.ids(),e.ids.get());
        for (Count i=0;i<size;++i) copy(live.row(i),e.data.get()+i*width,stop);
        checkpoint(stop);
        list[n++]=std::move(e);
        used+=cost;
        return true;
    } catch (const std::bad_alloc&) {
        // This copy is optional. It is not the live working set.
        clear();
        return false;
    }
}
bool Journal::restore(Prompt input,Prefix& live,std::stop_token stop) const {
    checkpoint(stop);
    ensure(!live.size(),E::internal_error);
    if (!chain_.count) return false;
    const auto& e=chain_.list[chain_.count-1];
    ensure(begins(input,e.key()) && live.width()==e.width && e.cost &&
           e.cost==price(e.size,e.width,config_.bytes-sizeof(Journal)),E::internal_error);
    try {
        for (Count i=0;i<e.size;++i) {
            checkpoint(stop);
            live.append(i,e.ids[i]);
            copy({e.data.get()+i*e.width,e.width},live.row(i).data(),stop);
        }
        checkpoint(stop);
        return true;
    } catch (...) {
        // Required rows failed. Do not silently switch to cold replay.
        live.discard();
        throw;
    }
}
} // namespace titan::decoder::v1::detail
